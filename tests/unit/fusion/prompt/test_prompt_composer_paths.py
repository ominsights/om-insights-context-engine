from context_engine.fusion.prompt.prompt_composer import PromptComposer, _DEFAULT_YAML


def test_prompt_composer_loads_default_yaml_after_package_moves():
	assert _DEFAULT_YAML.name == "prompt_templates.yaml"
	assert _DEFAULT_YAML.exists()

	composer=PromptComposer.from_yaml()

	assert composer.compose(domain="all")
