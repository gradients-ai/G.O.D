"""config_is_a_finetune on configs shaped like transformers': a text-only save of a multimodal original's language model
(Qwen3_5ForCausalLM / qwen3_5_text against Qwen3_5ForConditionalGeneration / qwen3_5) is a fine-tune of it."""

from validator.evaluation.model_checks import config_is_a_finetune


class Config:
    """A PretrainedConfig stand-in: attributes, and get_text_config returning text_config or the config itself."""

    def __init__(self, text_config=None, **attrs):
        self.text_config = text_config
        self.__dict__.update(attrs)

    def get_text_config(self):
        return self.text_config if self.text_config is not None else self


TEXT = dict(
    model_type="qwen3_5_text",
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=32,
    num_attention_heads=16,
    num_key_value_heads=4,
    head_dim=256,
    hidden_act="silu",
    max_position_embeddings=262144,
)


def original() -> Config:
    return Config(architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5", text_config=Config(**TEXT))


def text_only(**changes) -> Config:
    return Config(architectures=["Qwen3_5ForCausalLM"], **{**TEXT, **changes})


def test_a_text_only_save_of_the_originals_language_model_is_a_finetune():
    assert config_is_a_finetune(original(), text_only())


def test_the_full_multimodal_class_is_still_a_finetune():
    assert config_is_a_finetune(original(), original())


def test_a_text_only_model_of_another_shape_or_type_is_not():
    assert not config_is_a_finetune(original(), text_only(num_hidden_layers=40))
    assert not config_is_a_finetune(original(), text_only(hidden_size=2048))
    assert not config_is_a_finetune(original(), text_only(model_type="llama"))
    assert not config_is_a_finetune(original(), text_only(max_position_embeddings=4096))


def test_a_text_only_original_still_needs_the_same_class():
    plain = Config(architectures=["Qwen3ForCausalLM"], **{**TEXT, "model_type": "qwen3"})
    other_class = Config(architectures=["Qwen3ForSequenceClassification"], **{**TEXT, "model_type": "qwen3"})

    assert config_is_a_finetune(plain, plain)
    assert not config_is_a_finetune(plain, other_class)


def test_a_multimodal_submission_of_another_class_is_not_taken_for_the_language_model():
    other = Config(architectures=["OtherForConditionalGeneration"], model_type="qwen3_5", text_config=Config(**TEXT))

    assert not config_is_a_finetune(original(), other)
