"""Session-memory writer for post-turn persistence."""

import time
from typing import Any, Dict, List, Literal, Optional

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage

from context_engine.memory.compression.protocols import MemoryCompressionProtocol
from context_engine.memory.persistence.message_conversion import to_context_engine_message, to_langchain_message
from context_engine.memory.session_memory.base_store import BaseSessionMemoryStore
from context_engine.models.session import ChatMessage as CEChatMessage, SessionContext
from context_engine.scope import ScopeLedger, scope_frame_from_turn_meta


class SessionMemoryWriter:
	"""Writes the turn to session memory and maintains rolling summaries."""

	def __init__(
		self,
		session_memory_store: BaseSessionMemoryStore,
		language_model: BaseLanguageModel,
		*,
		max_token_limit: int,
		rollup_every_n_turns: int,
		keep_last_messages: int,
		compression_keep_recent: int,
		summary_update_every_n_turns: int,
		compression_strategy: Optional[MemoryCompressionProtocol],
	) -> None:
		self.session_memory_store=session_memory_store
		self.language_model=language_model
		self.max_token_limit=max_token_limit
		self.rollup_every_n_turns=rollup_every_n_turns
		self.keep_last_messages=keep_last_messages
		self.compression_keep_recent=compression_keep_recent
		self.summary_update_every_n_turns=summary_update_every_n_turns
		self.compression_strategy=compression_strategy

	def persist(
		self,
		memory: ConversationSummaryBufferMemory,
		business_id: str,
		session_id: str,
		user_id: Optional[str],
		user_text: str,
		ai_text: str,
		context: Optional[SessionContext] = None,
		turn_meta: Optional[Dict[str, Any]] = None,
		mode: Literal["full", "essential"] = "full",
	) -> Dict[str, Any]:
		"""Persist session memory with unified compression/rollup logic."""
		_ = memory, context
		timings={}

		redis_write_start=time.time()
		new_messages=[
			CEChatMessage(role="human", content=user_text, meta={}),
			CEChatMessage(role="ai", content=ai_text, meta=turn_meta or {}),
		]
		self.session_memory_store.append_messages(business_id, session_id, new_messages, user_id)
		timings["redis_initial_write_ms"]=(time.time() - redis_write_start) * 1000

		reload_start=time.time()
		latest_context=self.session_memory_store.load_context(business_id, session_id, user_id) or SessionContext(
			business_id=business_id, session_id=session_id, user_id=user_id, history=[], meta={})
		latest_context.meta=dict(latest_context.meta or {})
		timings["redis_reload_ms"]=(time.time() - reload_start) * 1000

		langchain_messages: List[BaseMessage]=[to_langchain_message(msg) for msg in (latest_context.history or [])]
		turn_count=int(latest_context.meta.get("turn_count", 0)) + 1
		total_turns=int(latest_context.meta.get("total_turns", 0)) + 1
		prior_summary=latest_context.meta.get("rolling_summary", "") or ""
		scope_ledger=ScopeLedger.from_session_meta(latest_context.meta)
		scope_frame=scope_frame_from_turn_meta(turn_meta or {})
		if scope_frame and scope_frame.has_executable_scope():
			scope_ledger.remember(scope_frame, turn_index=total_turns)

		compression_applied=False
		rollup_applied=False
		summary_updated=False
		updated_summary=prior_summary

		precommit_start=time.time()
		self.session_memory_store.update_meta(
			business_id,
			session_id,
			{
				"turn_count": turn_count,
				"total_turns": total_turns,
			},
			user_id,
		)
		timings["redis_meta_precommit_ms"]=(time.time() - precommit_start) * 1000

		if mode=="essential":
			timings["summary_generation_ms"]=0.0
		elif self.compression_strategy and langchain_messages:
			should_compress, reason=self.compression_strategy.should_compress(langchain_messages, turn_count)

			if should_compress:
				keep_count=min(self.compression_keep_recent, self.keep_last_messages)
				result=self.compression_strategy.compress_and_rollup(messages=langchain_messages,
																	 prior_summary=prior_summary,
																	 keep_recent=keep_count,
																	 max_token_limit=self.max_token_limit,
																	 turn_count=total_turns, )

				updated_summary=result["summary"]
				compression_applied=result["compression_applied"]
				rollup_applied=result["rollup_applied"]
				summary_updated=result["summary_updated"]
				timings.update(result.get("timings", {}))

				if result["retained_messages"]:
					retained_ce_messages=[to_context_engine_message(msg) for msg in result["retained_messages"]]
					latest_context.history=retained_ce_messages
					self.session_memory_store.save_context(latest_context)

				if reason=="turn_threshold_reached":
					turn_count=0

			elif turn_count % self.summary_update_every_n_turns==0 and turn_count >= 2:
				summary_gen_start=time.time()
				if not prior_summary and langchain_messages:
					updated_summary=self.compression_strategy.generate_rolling_summary(
						user_text, ai_text, prior_summary, full_history=langchain_messages, turn_count=total_turns)
				else:
					updated_summary=self.compression_strategy.generate_rolling_summary(
						user_text, ai_text, prior_summary, turn_count=total_turns)
				summary_updated=True
				timings["summary_generation_ms"]=(time.time() - summary_gen_start) * 1000

		elif turn_count % self.summary_update_every_n_turns==0 and turn_count >= 2 and not self.compression_strategy:
			summary_gen_start=time.time()
			updated_summary=self._fact_preserving_summary_without_strategy(
				user_text=user_text,
				ai_text=ai_text,
				prior_summary=prior_summary,
			)
			if updated_summary != prior_summary:
				summary_updated=True

			timings["summary_generation_ms"]=(time.time() - summary_gen_start) * 1000

		meta_update_start=time.time()
		meta_patch={
			"turn_count": turn_count,
			"total_turns": total_turns,
			"rolling_summary": str(updated_summary),
			"rolling_summary_turn": total_turns,
		}
		if scope_ledger.frames:
			meta_patch["scope_ledger"]=scope_ledger.to_meta()
		self.session_memory_store.update_meta(business_id, session_id, meta_patch, user_id)
		timings["redis_meta_update_ms"]=(time.time() - meta_update_start) * 1000

		if rollup_applied:
			trim_start=time.time()
			self.session_memory_store.trim_history_keep_last(business_id, session_id, self.keep_last_messages, user_id)
			timings["redis_trim_history_ms"]=(time.time() - trim_start) * 1000

		return {"compression_applied": compression_applied, "rollup_applied": rollup_applied,
				"summary_updated": summary_updated, "turn_count": turn_count, "total_turns": total_turns,
				"actual_turn_for_mongo": total_turns, "rolling_summary": updated_summary, "timings": timings,
				"scope_ledger": scope_ledger.to_meta(), "degraded_mode": mode=="essential"}

	def _fact_preserving_summary_without_strategy(
		self,
		*,
		user_text: str,
		ai_text: str,
		prior_summary: str,
	) -> str:
		"""Deterministic summary update used only when the custom strategy is unavailable."""
		lines: List[str]=[]
		if str(prior_summary or "").strip():
			lines.extend(str(prior_summary).strip().splitlines())
		if user_text:
			lines.append(f"- User exact turn: {' '.join(str(user_text).split())}")
		if ai_text:
			lines.append(f"- Assistant exact turn: {' '.join(str(ai_text).split())}")
		if not lines:
			return prior_summary

		char_cap=max(4000, int(self.max_token_limit or 1600) * 4)
		retained: List[str]=[]
		total=0
		for line in reversed(lines):
			line_len=len(line) + 1
			if retained and total + line_len > char_cap:
				break
			retained.append(line)
			total += line_len
		retained=list(reversed(retained))
		if len(retained) < len(lines):
			retained.insert(0, "[Older fallback summary lines trimmed to keep Redis memory bounded.]")
		return "\n".join(retained)
