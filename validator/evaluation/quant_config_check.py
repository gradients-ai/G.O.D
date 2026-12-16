"""Fixed-track check of a checkpoint's config.json quantization_config, run before vLLM loads it.

vLLM loads whatever the config describes, and the kernel it picks does not pin the format (W6A16, W3A16
and W2A16-asym-g64 all route to Humming; W4A8-int8 routes to Machete like W4A16), so the config
must spell out exactly the task's QuantFixedSpec:

- compressed-tensors, pack-quantized (int-quantized checkpoints do not load in vLLM 0.31).
- One config group targeting Linear, so every linear layer is quantised the same way.
- Weights: int, group strategy, the spec's bits, group size and symmetry, no activation reordering,
  bf16 scales (or none stated: older compressed-tensors omits scale_dtype and stores bf16).
- Input activations: none for A16; symmetric dynamic per-token 8-bit float/int for A8fp8/A8int8.
- Only lm_head ignored; no KV-cache scheme (the KV cache stays bf16), sparsity or transforms.

Everything else in the config must be the input model's (config_drift_failure). vLLM builds the model from the
submission's own config, so rms_norm_eps, rope_theta/rope_scaling, max_position_embeddings, tie_word_embeddings,
vocab or architecture fields would otherwise be free knobs that lower loss without compressing anything. The two
configs are compared as vLLM resolves them (quant_vllm.resolved_model_config), not as raw JSON: transformers 5
rewrites a v4 config on save (rope_theta and rope_scaling into rope_parameters, derived layer_types, head_dim,
null pad_token_id), so a raw diff would fail honest saves. Resolved, a faithful save
equals its input except for CONFIG_KEYS_FREE_TO_DIFFER.

Mixed precision (QuantMixedSpec) relaxes the one-group rule: any number of groups, each in one of the spec's layer
formats with bf16 activations. Every group targets "Linear" (at most one group: the default), exact module names or
"re:" patterns (re.match, as vLLM matches them). A layer takes the one group whose name or pattern matches it, else
the "Linear" group; a layer two groups name, or none and no "Linear" group, fails (mixed_layer_formats). The
validator checks the resolved formats against the shard headers before any GPU is spent.

Pure Python so it runs on CPU against parsed config dicts.
"""

import multiprocessing
import re
from collections.abc import Iterable


try:  # Python 3.11+: the parser behind re.compile, under its private name
    from re import _constants as _sre_constants
    from re import _parser as _sre_parse
except ImportError:  # Python 3.10
    import sre_constants as _sre_constants
    import sre_parse as _sre_parse

from core.models.quant_models import QuantActivationFormat
from core.models.quant_models import QuantFixedSpec
from core.models.quant_models import QuantMixedSpec
from core.models.quant_models import QuantTaskSpec


COMPRESSED_TENSORS_METHOD = "compressed-tensors"
PACK_QUANTIZED_FORMAT = "pack-quantized"
QUANTISED_TARGETS = ["Linear"]
IGNORED_MODULES = ["lm_head"]
ACTIVATION_TYPES = {QuantActivationFormat.FP8: "float", QuantActivationFormat.INT8: "int"}
# compressed-tensors writes scale_dtype as str(torch dtype); None is older versions that omit it.
ACCEPTED_SCALE_DTYPES = (None, "torch.bfloat16")
# Resolved-config keys a submission may change, at any depth. None reaches the scored model:
# - quantization_config: checked against the spec by quant_config_failure instead.
# - transformers_version: the writing library's version; to_dict() stamps the reader's anyway.
# - _name_or_path: the trainer scrubs it from the miner's copy (scrub_model_identity) and the resolver sets it to
#   the load path, so it differs for every honest submission.
# - dtype / torch_dtype (the v4 spelling): vLLM is always built with dtype=bfloat16, and save_pretrained writes the
#   in-memory dtype.
CONFIG_KEYS_FREE_TO_DIFFER = frozenset({"quantization_config", "transformers_version", "_name_or_path", "dtype", "torch_dtype"})
DRIFT_VALUE_MAX_CHARS = 80
LINEAR_TARGET = "Linear"
REGEX_TARGET_PREFIX = "re:"
MAX_REPORTED_LAYERS = 3
# Miner-written "re:" targets: caps on count and length, and a pattern subset that cannot backtrack badly (see
# _regex_target_failure). The subset is what keeps matching fast in the eval container and inside vLLM's own target
# matching, which have no time limit; on the validator matching is also run under a timeout
# (mixed_layer_formats_bounded) as a second guard.
MAX_TARGETS_PER_GROUP = 512
MAX_REGEX_TARGET_CHARS = 512
# Choice points (repeats and alternations) per pattern, alternatives per alternation, and "re:" targets per config: with
# these, the worst pattern backtracks polynomially on a short name and the whole config resolves in well under a second.
MAX_REGEX_TARGET_CHOICES = 3
MAX_REGEX_ALTERNATIVES = 8
MAX_REGEX_TARGETS = 32
_INLINE_FLAGS = re.compile(r"(?<!\\)\(\?[aiLmsux]+\)")
_REPEAT_OPS = (_sre_constants.MAX_REPEAT, _sre_constants.MIN_REPEAT)
_SINGLE_CHARACTER_OPS = (_sre_constants.LITERAL, _sre_constants.NOT_LITERAL, _sre_constants.ANY, _sre_constants.IN)
_ALLOWED_REGEX_OPS = (*_REPEAT_OPS, *_SINGLE_CHARACTER_OPS, _sre_constants.AT, _sre_constants.SUBPATTERN, _sre_constants.BRANCH)


def _mismatch(where: str, actual: dict, expected: dict) -> str | None:
    for key, value in expected.items():
        if actual.get(key) != value:
            return f"{where}.{key} is {actual.get(key)!r}, expected {value!r}"
    return None


def _expected_weights(spec: QuantFixedSpec) -> dict:
    return {
        "type": "int",
        "strategy": "group",
        "num_bits": spec.weight_bits,
        "group_size": spec.group_size,
        "symmetric": spec.symmetric,
        "actorder": None,
    }


def _weights_failure(where: str, weights: dict, spec: QuantFixedSpec) -> str | None:
    failure = _mismatch(where, weights, _expected_weights(spec))
    if failure is None and weights.get("scale_dtype") not in ACCEPTED_SCALE_DTYPES:
        return f"{where}.scale_dtype is {weights['scale_dtype']!r}, expected 'torch.bfloat16'"
    return failure


def _input_activations_failure(where: str, activations: dict | None, spec: QuantFixedSpec) -> str | None:
    if spec.activation == QuantActivationFormat.BF16:
        return None if activations is None else f"{where}.input_activations must be null for {spec.name}"
    if not isinstance(activations, dict):
        return f"{where}.input_activations is missing; {spec.name} quantises activations"
    expected = {
        "type": ACTIVATION_TYPES[spec.activation],
        "num_bits": 8,
        "strategy": "token",
        "dynamic": True,
        "symmetric": True,
    }
    return _mismatch(f"{where}.input_activations", activations, expected)


def _config_group_failure(name: str, group: dict, spec: QuantFixedSpec) -> str | None:
    where = f"config_groups.{name}"
    failure = _mismatch(where, group, {"targets": QUANTISED_TARGETS, "output_activations": None})
    if failure is not None:
        return failure
    if group.get("format") not in (None, PACK_QUANTIZED_FORMAT):
        return f"{where}.format is {group['format']!r}, expected {PACK_QUANTIZED_FORMAT!r}"
    weights = group.get("weights")
    if not isinstance(weights, dict):
        return f"{where}.weights is missing"
    return _weights_failure(f"{where}.weights", weights, spec) or _input_activations_failure(
        where, group.get("input_activations"), spec
    )


def _top_level_failure(config: object) -> tuple[str | None, dict]:
    """Why the parts shared by every fixed-track config are wrong (None when right), and its config_groups."""
    if not isinstance(config, dict):
        return "config.json is not a JSON object", {}
    quant_config = config.get("quantization_config")
    if not isinstance(quant_config, dict):
        return "config.json has no quantization_config", {}
    expected = {
        "quant_method": COMPRESSED_TENSORS_METHOD,
        "format": PACK_QUANTIZED_FORMAT,
        "ignore": IGNORED_MODULES,
        "kv_cache_scheme": None,
    }
    failure = _mismatch("quantization_config", quant_config, expected)
    if failure is not None:
        return failure, {}
    for extra in ("sparsity_config", "transform_config"):
        if quant_config.get(extra):
            return f"quantization_config.{extra} must be empty", {}
    groups = quant_config.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        return "quantization_config.config_groups must hold at least one group", {}
    for name, group in groups.items():
        if not isinstance(group, dict):
            return f"config_groups.{name} is not an object", {}
    return None, groups


def quant_config_failure(config: object, spec: QuantTaskSpec) -> str | None:
    """Why parsed config.json does not describe a spec checkpoint, or None when it does. For mixed precision this checks
    every group but not which layers they cover (mixed_layer_formats)."""
    failure, groups = _top_level_failure(config)
    if failure is not None:
        return failure
    if isinstance(spec, QuantMixedSpec):
        failure, _ = _mixed_groups(groups, spec)
        return failure
    if len(groups) != 1:
        return "quantization_config.config_groups must hold exactly one group"
    ((name, group),) = groups.items()
    return _config_group_failure(name, group, spec)


def _group_format(where: str, group: dict, spec: QuantMixedSpec) -> tuple[str | None, QuantFixedSpec | None]:
    """The layer format a mixed-precision group states, or why it states none the spec allows."""
    weights = group.get("weights")
    if not isinstance(weights, dict):
        return f"{where}.weights is missing", None
    try:
        layer_format = QuantFixedSpec(
            weight_bits=weights.get("num_bits"),
            activation=spec.activation,
            group_size=weights.get("group_size"),
            symmetric=weights.get("symmetric"),
        )
    except ValueError:
        return f"{where}.weights is not an int format with num_bits, group_size and symmetric", None
    if not spec.allows(layer_format):
        return f"{where}.weights is {layer_format.name}, not a {spec.name} layer format", None
    return _config_group_failure(where.removeprefix("config_groups."), group, layer_format), layer_format


def _single_character(item: tuple) -> bool:
    return item[0] in _SINGLE_CHARACTER_OPS


def _regex_items(parsed) -> Iterable[tuple]:
    """Every (op, argument) node of a parsed pattern, nested ones included."""
    for op, argument in parsed:
        yield op, argument
        if op in _REPEAT_OPS:
            yield from _regex_items(argument[2])
        elif op is _sre_constants.SUBPATTERN:
            yield from _regex_items(argument[-1])
        elif op is _sre_constants.BRANCH:
            for branch in argument[1]:
                yield from _regex_items(branch)


def _has_choices(parsed) -> bool:
    return any(op in _REPEAT_OPS or op is _sre_constants.BRANCH for op, _ in _regex_items(parsed))


def _regex_target_failure(pattern: str) -> str | None:
    """Why a "re:" pattern is outside the allowed subset, or None. Allowed: literals, character classes, anchors, groups,
    inline flags at the start, and at most MAX_REGEX_TARGET_CHOICES choice points. A choice point is a repeat (*, +, ?,
    {m,n}) of one character or character class, an optional group without choices inside ("(model\\.)?"), or an
    alternation of up to MAX_REGEX_ALTERNATIVES non-empty alternatives. No lookaround, backreferences or other repeated
    groups. Matching such a pattern takes at most polynomial time in the name's length, so no layer, fused-layer or
    class name can make it backtrack for long."""
    flags = next((m for m in _INLINE_FLAGS.finditer(pattern) if m.start() > 0), None)
    if flags is not None:
        return f"has inline flags {flags.group()!r} after the start"
    parsed = _sre_parse.parse(pattern)
    choices = 0
    for op, argument in _regex_items(parsed):
        if op in _REPEAT_OPS:
            _, most, body = argument
            body = list(body)
            single = len(body) == 1 and _single_character(body[0])
            if not single and not (most == 1 and not _has_choices(body)):
                return "repeats a group (repeat one character or character class, or make a fixed group optional)"
            choices += 1
        elif op is _sre_constants.BRANCH:
            alternatives = argument[1]
            if any(not alternative for alternative in alternatives):
                return "has an empty alternative"
            if len(alternatives) > MAX_REGEX_ALTERNATIVES:
                return f"has an alternation of {len(alternatives)} (at most {MAX_REGEX_ALTERNATIVES})"
            choices += 1
        elif op not in _ALLOWED_REGEX_OPS:
            return f"uses {str(op).lower()} (lookaround, backreferences and conditionals are not allowed)"
    if choices > MAX_REGEX_TARGET_CHOICES:
        return f"has {choices} repeats and alternations (at most {MAX_REGEX_TARGET_CHOICES})"
    return None


def _target_failure(where: str, targets: object) -> str | None:
    if not isinstance(targets, list) or not targets or not all(isinstance(target, str) and target for target in targets):
        return f"{where}.targets must be a non-empty list of strings"
    if len(targets) > MAX_TARGETS_PER_GROUP:
        return f"{where}.targets has over {MAX_TARGETS_PER_GROUP} entries"
    for target in targets:
        if target.startswith(REGEX_TARGET_PREFIX):
            if len(target) > MAX_REGEX_TARGET_CHARS:
                return f"{where}.targets pattern is over {MAX_REGEX_TARGET_CHARS} characters"
            pattern = target[len(REGEX_TARGET_PREFIX) :]
            try:
                re.compile(pattern)
                reason = _regex_target_failure(pattern)
            except Exception as e:  # re.error, but also RecursionError / OverflowError on hostile patterns
                return f"{where}.targets pattern {target!r} does not compile: {type(e).__name__}: {e}"
            if reason is not None:
                return f"{where}.targets pattern {target!r} {reason}"
    return None


def _mixed_groups(groups: dict, spec: QuantMixedSpec) -> tuple[str | None, list[tuple[list[str], QuantFixedSpec]]]:
    """Each group's targets and layer format, or why a group is not allowed."""
    resolved: list[tuple[list[str], QuantFixedSpec]] = []
    for name, group in groups.items():
        where = f"config_groups.{name}"
        targets = group.get("targets")
        failure = _target_failure(where, targets)
        if failure is not None:
            return failure, []
        # A group's own check holds its targets to ["Linear"]; mixed precision checks them here instead.
        failure, layer_format = _group_format(where, {**group, "targets": QUANTISED_TARGETS}, spec)
        if failure is not None:
            return failure, []
        resolved.append((targets, layer_format))
    regex_targets = sum(target.startswith(REGEX_TARGET_PREFIX) for targets, _ in resolved for target in targets)
    if regex_targets > MAX_REGEX_TARGETS:
        return f"config has {regex_targets} 're:' targets (at most {MAX_REGEX_TARGETS})", []
    if sum(LINEAR_TARGET in targets for targets, _ in resolved) > 1:
        return f"only one config group may target {LINEAR_TARGET!r}", []
    return None, resolved


def _names(target: str, module: str) -> bool:
    if target.startswith(REGEX_TARGET_PREFIX):
        return re.match(target[len(REGEX_TARGET_PREFIX) :], module) is not None
    return target == module


def mixed_layer_formats(
    config: object, spec: QuantMixedSpec, modules: Iterable[str]
) -> tuple[str | None, dict[str, QuantFixedSpec]]:
    """The layer format config.json gives each of modules (quantised Linear prefixes, unfused), or why it cannot."""
    failure, groups = _top_level_failure(config)
    if failure is not None:
        return failure, {}
    failure, resolved = _mixed_groups(groups, spec)
    if failure is not None:
        return failure, {}
    modules = list(modules)
    known = set(modules)
    for targets, _ in resolved:
        for target in targets:
            if target != LINEAR_TARGET and not target.startswith(REGEX_TARGET_PREFIX) and target not in known:
                return f"target {target!r} is not {LINEAR_TARGET!r}, a 're:' pattern or a quantised layer name", {}
    default = next((layer_format for targets, layer_format in resolved if LINEAR_TARGET in targets), None)
    formats: dict[str, QuantFixedSpec] = {}
    uncovered: list[str] = []
    for module in modules:
        named = [
            layer_format
            for targets, layer_format in resolved
            if any(_names(target, module) for target in targets if target != LINEAR_TARGET)
        ]
        if len(named) > 1:
            return f"{module} is named by {len(named)} config groups; name each layer in at most one", {}
        layer_format = named[0] if named else default
        if layer_format is None:
            uncovered.append(module)
        else:
            formats[module] = layer_format
    if uncovered:
        return f"{len(uncovered)} layers are in no config group, e.g. {uncovered[:MAX_REPORTED_LAYERS]}", {}
    return None, formats


def _resolve_in_child(conn, config: object, spec: QuantMixedSpec, modules: list[str]) -> None:
    try:
        conn.send(mixed_layer_formats(config, spec, modules))
    except Exception as e:  # a hostile pattern can raise while matching too: a scored fail, not a crash
        conn.send((f"config targets could not be resolved: {type(e).__name__}", {}))
    finally:
        conn.close()


def mixed_layer_formats_bounded(
    config: object, spec: QuantMixedSpec, modules: Iterable[str], timeout_s: float
) -> tuple[str | None, dict[str, QuantFixedSpec]]:
    """mixed_layer_formats in a forked child killed after timeout_s: miner "re:" targets run on the validator, and a
    catastrophically backtracking pattern must fail that repo, not hang the scoring loop. Blocking; call it in a thread.
    Raises OSError when the child cannot be started."""
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_resolve_in_child, args=(sender, config, spec, list(modules)), daemon=True)
    try:
        child.start()
    except BaseException:  # e.g. OSError when the host cannot fork: ours, not the miner's; the caller retries it
        receiver.close()
        sender.close()
        raise
    sender.close()
    try:
        if receiver.poll(timeout_s):
            return receiver.recv()
        return f"config targets took over {timeout_s:g}s to resolve", {}
    except EOFError:
        return "config targets could not be resolved", {}
    finally:
        receiver.close()
        if child.is_alive():
            child.kill()
        child.join()


def mixed_config_mismatch(config_formats: dict[str, QuantFixedSpec], stored_formats: dict[str, QuantFixedSpec]) -> str | None:
    """Where the formats config.json states differ from the formats the weights are stored in, or None."""
    differing = sorted(name for name in stored_formats if config_formats.get(name) != stored_formats[name])
    if not differing:
        return None
    shown = ", ".join(
        f"{name} config {config_formats[name].name if name in config_formats else None} weights {stored_formats[name].name}"
        for name in differing[:MAX_REPORTED_LAYERS]
    )
    return f"config does not match the weights in {len(differing)} layers: {shown}"


def _shown(value: object) -> str:
    text = repr(value)
    return text if len(text) <= DRIFT_VALUE_MAX_CHARS else text[: DRIFT_VALUE_MAX_CHARS - 3] + "..."


def config_drift_failure(submitted: dict, base: dict, where: str = "config") -> str | None:
    """The first resolved-config field where the submission differs from the input model, or None.

    Both dicts are full resolved configs (defaults filled in), so a key missing on one side is a difference too:
    a submission cannot drop a field to fall back on a class default the input model overrides.
    """
    for key in sorted(set(submitted) | set(base)):
        if key in CONFIG_KEYS_FREE_TO_DIFFER:
            continue
        path = f"{where}.{key}"
        if key not in base:
            return f"{path} is set ({_shown(submitted[key])}) but the input model has no {key}"
        if key not in submitted:
            return f"{path} is missing; the input model has {_shown(base[key])}"
        value, expected = submitted[key], base[key]
        if isinstance(value, dict) and isinstance(expected, dict):
            failure = config_drift_failure(value, expected, path)
            if failure is not None:
                return failure
        elif value != expected:
            return f"{path} is {_shown(value)}, the input model has {_shown(expected)}"
    return None
