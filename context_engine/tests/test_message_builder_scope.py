from types import SimpleNamespace

from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder


class _Composer:
	def compose(self, **_kwargs):
		return "base system"


def test_document_ids_filter_adds_document_scoped_prompt_context():
	builder=DefaultMessageBuilder(prompt_composer=_Composer())
	context=SimpleNamespace(
		request=SimpleNamespace(filters={"document_ids": ["doc-1", "doc-2"]}, response_mode="auto", domain="all"),
		resources=[],
		kb_context=None,
		policy=None,
	)

	messages=builder.build_system_prefix(context)

	assert "DOCUMENT-SCOPED CONTEXT" in messages[0].content
	assert "selected document content" in messages[0].content
