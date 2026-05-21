from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from context_engine.memory.compression.compression_strategy import DefaultCompressionStrategy


class _LLM:
	def __init__(self, content: str = "", raises: Exception | None = None):
		self.content=content
		self.raises=raises
		self.prompts=[]

	def invoke(self, prompt):
		self.prompts.append(prompt)
		if self.raises:
			raise self.raises
		return SimpleNamespace(content=self.content)


def test_fact_preserving_summary_prompt_keeps_exact_fact_anchors():
	llm=_LLM(
		"Acme Agreement: Clause 4.2 requires 90 days written notice and "
		"sets a Rs. 5,00,000 liability cap. User prefers concise source-linked summaries."
	)
	strategy=DefaultCompressionStrategy(llm, max_summary_tokens=2400)

	summary=strategy.generate_rolling_summary(
		"Review Acme Agreement clause 4.2. Notice period is 90 days and cap is Rs. 5,00,000.",
		"Clause 4.2 confirms the 90 days written notice requirement.",
		"",
		turn_count=2,
	)

	assert "90 days written notice" in summary
	assert "Rs. 5,00,000" in summary
	assert "Clause 4.2" in summary
	assert "exact numbers, amounts, dates" in llm.prompts[0]
	assert "user preferences" in llm.prompts[0]


def test_summary_failure_uses_fact_preserving_fallback_not_generic_langchain_summary():
	llm=_LLM(raises=RuntimeError("provider down"))
	strategy=DefaultCompressionStrategy(llm, max_summary_tokens=2400)

	summary=strategy.generate_rolling_summary(
		"Remember that Acme requires 90 days written notice.",
		"Noted. Acme notice period is 90 days.",
		"Prior: Beta document has a 30 June 2026 renewal deadline.",
		turn_count=3,
	)

	assert "Beta document has a 30 June 2026 renewal deadline" in summary
	assert "Acme requires 90 days written notice" in summary
	assert "Noted. Acme notice period is 90 days" in summary


def test_adaptive_summary_cap_grows_by_configured_tiers_and_stops_at_hard_cap():
	strategy=DefaultCompressionStrategy(
		_LLM("ok"),
		max_summary_tokens=2400,
		adaptive_summary_enabled=True,
		adaptive_summary_turn_tiers=[
			{"min_turns": 20, "max_summary_tokens": 3200},
			{"min_turns": 50, "max_summary_tokens": 5000},
		],
		adaptive_summary_hard_cap_tokens=4200,
	)

	assert strategy._summary_token_cap(turn_count=3) == 2400
	assert strategy._summary_token_cap(turn_count=20) == 3200
	assert strategy._summary_token_cap(turn_count=50) == 4200


def test_summary_recompression_prompt_prioritizes_fact_anchors_before_narrative():
	llm=_LLM("condensed with 90 days and Acme")
	strategy=DefaultCompressionStrategy(llm, max_summary_tokens=5)

	summary=strategy._enforce_summary_cap(
		" ".join(["Acme has 90 days written notice and a Rs. 5,00,000 cap"] * 20),
		turn_count=10,
	)

	assert summary.startswith("condensed with 90")
	assert len(strategy.compressor.encoder.encode(summary)) <= 5
	assert "preserving exact fact anchors first" in llm.prompts[0]
	assert "user preferences" in llm.prompts[0]


def test_compress_and_rollup_passes_adaptive_turn_count_to_summary_cap():
	llm=_LLM(" ".join(["summary"] * 2500))
	strategy=DefaultCompressionStrategy(
		llm,
		max_summary_tokens=10,
		adaptive_summary_enabled=True,
		adaptive_summary_turn_tiers=[{"min_turns": 2, "max_summary_tokens": 3200}],
		adaptive_summary_hard_cap_tokens=3200,
	)
	result=strategy.compress_and_rollup(
		messages=[
			HumanMessage(content="The notice period is 90 days."),
			AIMessage(content="Confirmed: 90 days written notice."),
			HumanMessage(content="Now keep this turn raw."),
		],
		prior_summary="",
		keep_recent=1,
		max_token_limit=4800,
		turn_count=2,
	)

	assert result["compression_applied"] is True
	assert result["summary_updated"] is True
	assert len(strategy.compressor.encoder.encode(result["summary"])) <= 3200
