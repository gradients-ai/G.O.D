"""MLX compression contracts: the nine named formats, the spec's wire form and the kind of every spec."""

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError

from core.models.payload_models import StoredTrainRequestQuant
from core.models.quant_models import QUANT_KIND_FORMATS
from core.models.quant_models import QUANT_KIND_SPEC_TYPES
from core.models.quant_models import QUANT_MLX_GROUP_SIZES
from core.models.quant_models import QUANT_MLX_WEIGHT_BITS
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMixedFormat
from core.models.quant_models import QuantMlxFormat
from core.models.quant_models import QuantMlxSpec
from core.models.quant_models import QuantTaskSpec
from core.models.quant_models import parse_quant_format
from core.models.quant_models import quant_format_of
from core.models.quant_models import quant_kind_of
from core.models.task_models import TaskType


TASK_SPEC = TypeAdapter(QuantTaskSpec)


def test_the_nine_formats_are_every_bits_and_group_size():
    specs = {quant_format.spec() for quant_format in QuantMlxFormat}

    assert len(QuantMlxFormat) == 9
    assert specs == {
        QuantMlxSpec(bits=bits, group_size=group_size) for bits in QUANT_MLX_WEIGHT_BITS for group_size in QUANT_MLX_GROUP_SIZES
    }


@pytest.mark.parametrize("quant_format", list(QuantMlxFormat))
def test_a_format_is_named_like_its_spec(quant_format):
    assert quant_format.spec().name == quant_format.value
    assert quant_format_of(quant_format.spec()) == quant_format
    assert parse_quant_format(quant_format.value) == quant_format


@pytest.mark.parametrize("fields", [dict(bits=5, group_size=64), dict(bits=1, group_size=64), dict(bits=4, group_size=16)])
def test_a_spec_outside_the_formats_is_rejected(fields):
    with pytest.raises(ValidationError):
        QuantMlxSpec(**fields)


def test_a_spec_has_no_extra_fields_and_one_mode():
    with pytest.raises(ValidationError):
        QuantMlxSpec(bits=4, group_size=64, mode="mxfp4")
    with pytest.raises(ValidationError):
        QuantMlxSpec(bits=4, group_size=64, symmetric=True)


@pytest.mark.parametrize(
    "quant_format",
    [QuantFormat.W3A16_ASYM_G128, QuantMixedFormat.MIXED_3_0, QuantMlxFormat.MLX_3BIT_G32],
)
def test_every_kind_of_spec_round_trips_as_its_own_type(quant_format):
    spec = quant_format.spec()

    loaded = TASK_SPEC.validate_json(spec.model_dump_json())

    assert loaded == spec
    assert type(loaded) is type(spec)
    assert parse_quant_format(quant_format.value) == quant_format


def test_the_wire_form_of_an_mlx_spec():
    assert QuantMlxFormat.MLX_4BIT_G64.spec().model_dump() == {"kind": "mlx", "bits": 4, "group_size": 64, "mode": "affine"}


def test_kind_of_a_spec():
    assert quant_kind_of(None) == QuantKind.FREE
    assert quant_kind_of(QuantFormat.W2A16_ASYM_G64.spec()) == QuantKind.FIXED
    assert quant_kind_of(QuantMixedFormat.MIXED_2_5.spec()) == QuantKind.MIXED
    assert quant_kind_of(QuantMlxFormat.MLX_2BIT_G128.spec()) == QuantKind.MLX


def test_every_kind_but_free_has_a_spec_type_and_formats():
    fixed_track = set(QuantKind) - {QuantKind.FREE}

    assert set(QUANT_KIND_SPEC_TYPES) == fixed_track
    assert set(QUANT_KIND_FORMATS) == fixed_track
    for kind, formats in QUANT_KIND_FORMATS.items():
        assert all(isinstance(quant_format.spec(), QUANT_KIND_SPEC_TYPES[kind]) for quant_format in formats)


def test_format_values_are_unique_across_kinds():
    values = [quant_format.value for formats in QUANT_KIND_FORMATS.values() for quant_format in formats]

    assert len(values) == len(set(values))
    with pytest.raises(ValueError):
        parse_quant_format("mlx-5bit-g64")


def test_a_stored_train_request_carries_an_mlx_spec():
    request = StoredTrainRequestQuant.model_validate(
        {
            "model": "org/model",
            "task_id": "task-1",
            "hours_to_complete": 2.0,
            "dataset": "s3://bucket/train.json",
            "dataset_type": {"field_instruction": "instruction", "field_output": "output"},
            "file_format": "s3",
            "task_type": TaskType.QUANTFIXEDTASK.value,
            "quant_spec": {"kind": "mlx", "bits": 3, "group_size": 32},
        }
    )

    assert request.quant_spec == QuantMlxFormat.MLX_3BIT_G32.spec()
