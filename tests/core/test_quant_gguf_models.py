"""The GGUF task spec and its formats."""

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError

from core.models.quant_models import QUANT_GGUF_FILE_TYPE_BITS
from core.models.quant_models import QUANT_KIND_FORMATS
from core.models.quant_models import QUANT_KIND_SPEC_TYPES
from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantGgufSpec
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantTaskSpec
from core.models.quant_models import quant_kind_of


def test_the_file_types_are_the_agreed_twelve() -> None:
    assert sorted(QUANT_GGUF_FILE_TYPE_BITS.items()) == [
        ("IQ2_M", 2),
        ("IQ2_S", 2),
        ("IQ2_XS", 2),
        ("IQ2_XXS", 2),
        ("IQ3_M", 3),
        ("IQ3_S", 3),
        ("IQ3_XS", 3),
        ("IQ3_XXS", 3),
        ("IQ4_XS", 4),
        ("Q2_K", 2),
        ("Q3_K_M", 3),
        ("Q4_K_M", 4),
    ]


@pytest.mark.parametrize("quant_format", list(QuantGgufFormat))
def test_each_format_is_one_named_file_type(quant_format) -> None:
    spec = quant_format.spec()

    assert quant_format.value == spec.name == f"gguf-{spec.file_type}"
    assert spec.kind == "gguf" and spec.bits == QUANT_GGUF_FILE_TYPE_BITS[spec.file_type]
    assert quant_kind_of(spec) is QuantKind.GGUF


def test_there_is_one_format_per_file_type() -> None:
    assert {quant_format.spec().file_type for quant_format in QuantGgufFormat} == set(QUANT_GGUF_FILE_TYPE_BITS)
    assert QUANT_KIND_FORMATS[QuantKind.GGUF] is QuantGgufFormat and QUANT_KIND_SPEC_TYPES[QuantKind.GGUF] is QuantGgufSpec


@pytest.mark.parametrize("file_type", ["Q8_0", "Q4_K_S", "F16", "q4_k_m", "", "Q4_K_M "])
def test_any_other_file_type_is_refused(file_type) -> None:
    with pytest.raises(ValidationError):
        QuantGgufSpec(file_type=file_type)


def test_a_stored_spec_reads_back_as_gguf() -> None:
    spec = QuantGgufFormat.GGUF_IQ3_XXS.spec()

    read = TypeAdapter(QuantTaskSpec).validate_json(spec.model_dump_json())

    assert read == spec and isinstance(read, QuantGgufSpec)


def test_a_spec_holds_nothing_but_its_file_type() -> None:
    with pytest.raises(ValidationError):
        QuantGgufSpec(file_type="Q4_K_M", bits=8)
