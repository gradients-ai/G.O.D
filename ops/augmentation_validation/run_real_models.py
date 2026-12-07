"""Validate version 2 augmentation on real checkpoints: damage curve, indistinguishability AUCs and recoverability.

For each model: measure the base init loss on a fixed sample; for each seeded version 2 config (drawn with the
validator's draw) and each damage scale, augment from CPU snapshots of the targeted tensors, record the augmented
over base loss ratio and score every check; then fine-tune briefly from the augmented weights and from the base
weights over a small learning-rate grid and compare the final eval losses. Needs a GPU.

    python -m ops.augmentation_validation.run_real_models --models Qwen/Qwen2.5-0.5B-Instruct \\
        --dataset data.json --fields instruction output --output report.json
"""

import argparse
import contextlib
import io
import json
import random
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from core.models.model_prep_models import AugmentationConfig
from ops.augmentation_validation.checks import WEIGHT_CHECKS
from ops.augmentation_validation.checks import CheckAuc
from ops.augmentation_validation.checks import auc
from ops.augmentation_validation.checks import bit_equal_fraction
from ops.augmentation_validation.checks import float_parameters
from ops.augmentation_validation.checks import run_weight_checks
from ops.augmentation_validation.checks import weight_matrices
from trainer.model_prep.augmentation import augment_model
from trainer.model_prep.augmentation import targeted_parameter_names
from validator.tasks.prep.augmentation import draw_mixed_config


try:
    from peft import LoraConfig
    from peft import get_peft_model
except ImportError:
    LoraConfig = None
    get_peft_model = None


CONFIG_SOURCE = "validator.tasks.prep.augmentation.draw_mixed_config"
CONFIG_SEED_OFFSET = 1_000
DATA_SEED = 0
WARMUP_FRACTION = 0.1
GRAD_CLIP = 1.0
LORA_RANK = 16


class ScaleScores(BaseModel):
    """Check scores of one augmented copy of a model."""

    config_seed: int
    damage_scale: float
    loss: float
    loss_ratio: float
    bit_equal: float
    checks: dict[str, float]


class RecoveryRun(BaseModel):
    """One short fine-tune: from the base weights (damage_scale None) or from an augmented copy."""

    damage_scale: float | None
    learning_rate: float
    start_loss: float
    final_loss: float
    steps: int
    seconds: float


class RecoverySummary(BaseModel):
    """Best learning rate and final eval loss at one damage scale, against the best base run."""

    damage_scale: float
    loss_ratio: float
    best_learning_rate: float
    best_final_loss: float
    base_best_learning_rate: float
    base_best_final_loss: float
    gap: float


class ModelReport(BaseModel):
    model_id: str
    base_loss: float
    clean_checks: dict[str, float]
    augmented: list[ScaleScores]
    recovery: list[RecoveryRun]
    recovery_summary: list[RecoverySummary]


class ValidationReport(BaseModel):
    config_source: str
    configs: list[AugmentationConfig]
    scales: list[float]
    learning_rates: list[float]
    finetune_method: Literal["full", "lora"]
    models: list[ModelReport]
    aucs: list[CheckAuc]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", required=True, help="Hugging Face model ids")
    parser.add_argument("--dataset", required=True, help="Path or URL of a JSON list of text records")
    parser.add_argument("--fields", nargs="+", default=["instruction", "output"],
                        help="Record fields joined with newlines into one training text")
    parser.add_argument("--scales", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0, 8.0], help="Damage scales")
    parser.add_argument("--seeds", type=int, default=4, help="Version 2 configs drawn per run")
    parser.add_argument("--finetune-steps", type=int, default=200, help="Optimizer steps per recovery run")
    parser.add_argument("--finetune-hours", type=float, default=None,
                        help="Wall-clock cap per recovery run; the run stops at the steps or the cap")
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[1e-5, 3e-5, 1e-4, 3e-4])
    parser.add_argument("--lora", action="store_true", help="Recover with LoRA adapters (needs peft) instead of full fine-tuning")
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", required=True, help="JSON report path")
    return parser.parse_args(argv)


# --- Data ---

def load_records(source: str) -> list[dict]:
    """JSON list of records from a local path or an http(s) URL."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source) as response:
            return json.loads(response.read())
    return json.loads(Path(source).read_text())


def record_text(record: dict, fields: list[str]) -> str:
    """The record's non-empty fields, in order, joined with newlines."""
    return "\n".join(str(record[field]) for field in fields if record.get(field))


def split_texts(records: list[dict], fields: list[str], eval_samples: int) -> tuple[list[str], list[str]]:
    """Shuffle the non-empty texts with a fixed seed; the first eval_samples are the eval set, the rest train."""
    texts = [text for text in (record_text(record, fields) for record in records) if text.strip()]
    random.Random(DATA_SEED).shuffle(texts)
    return texts[:eval_samples], texts[eval_samples:]


def tokenize(tokenizer, texts: list[str], max_length: int) -> list[list[int]]:
    return [tokenizer(text, truncation=True, max_length=max_length)["input_ids"] for text in texts]


def batches(token_ids: list[list[int]], batch_size: int, pad_id: int) -> list[dict[str, torch.Tensor]]:
    """Right-padded causal LM batches; padding is masked out of attention and labels."""
    out = []
    for start in range(0, len(token_ids), batch_size):
        chunk = token_ids[start: start + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, ids in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention[row, : len(ids)] = 1
        out.append({"input_ids": input_ids, "attention_mask": attention, "labels": input_ids.masked_fill(attention == 0, -100)})
    return out


# --- Loss and training ---

def eval_loss(model: torch.nn.Module, eval_batches: list[dict[str, torch.Tensor]]) -> float:
    """Token-weighted mean causal LM loss over the eval batches."""
    model.eval()
    device = next(model.parameters()).device
    total, tokens = 0.0, 0
    with torch.no_grad():
        for batch in eval_batches:
            batch = {key: value.to(device) for key, value in batch.items()}
            count = int((batch["labels"][:, 1:] != -100).sum())
            total += model(**batch).loss.float().item() * count
            tokens += count
    return total / tokens


def _cycle(items: list) -> Iterator:
    while True:
        yield from items


def finetune(
    model: torch.nn.Module,
    train_batches: list[dict[str, torch.Tensor]],
    learning_rate: float,
    steps: int,
    max_seconds: float | None,
) -> int:
    """AdamW on the trainable parameters with linear warmup then constant rate; returns the steps taken."""
    model.train()
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)
    warmup = max(1, int(WARMUP_FRACTION * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
    start = time.monotonic()
    taken = 0
    for batch in _cycle(train_batches):
        if taken >= steps or (max_seconds is not None and time.monotonic() - start >= max_seconds):
            break
        loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        taken += 1
    return taken


# --- Weights ---

def snapshot(model: torch.nn.Module, names: list[str]) -> dict[str, torch.Tensor]:
    """CPU copies of the named parameters."""
    params = dict(model.named_parameters())
    return {name: params[name].detach().to("cpu", copy=True) for name in names}


def restore(model: torch.nn.Module, saved: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in saved.items():
            params[name].copy_(tensor)


def augment_at(model: torch.nn.Module, config: AugmentationConfig, scale: float, saved: dict[str, torch.Tensor]) -> None:
    """Restore the snapshot, then augment at the damage scale."""
    restore(model, saved)
    with contextlib.redirect_stdout(io.StringIO()):
        augment_model(model, config, scale)


# --- Summaries ---

def summarise_recovery(runs: list[RecoveryRun], loss_ratios: dict[float, float]) -> list[RecoverySummary]:
    """Per damage scale, the learning rate with the lowest final loss and its gap to the best base run."""
    base_best = min((run for run in runs if run.damage_scale is None), key=lambda run: run.final_loss)
    summaries = []
    for scale in sorted({run.damage_scale for run in runs if run.damage_scale is not None}):
        best = min((run for run in runs if run.damage_scale == scale), key=lambda run: run.final_loss)
        summaries.append(RecoverySummary(
            damage_scale=scale,
            loss_ratio=loss_ratios[scale],
            best_learning_rate=best.learning_rate,
            best_final_loss=best.final_loss,
            base_best_learning_rate=base_best.learning_rate,
            base_best_final_loss=base_best.final_loss,
            gap=best.final_loss - base_best.final_loss,
        ))
    return summaries


def pooled_aucs(models: list[ModelReport], scales: list[float]) -> list[CheckAuc]:
    """Per damage scale and check: AUC of every augmented copy in the pool against every model's clean score."""
    clean = [model.clean_checks for model in models]
    rows = []
    for scale in scales:
        augmented = [scores.checks for model in models for scores in model.augmented if scores.damage_scale == scale]
        rows += [
            CheckAuc(condition=f"scale {scale:g}", check=check,
                     auc=auc([s[check] for s in augmented], [s[check] for s in clean]))
            for check in WEIGHT_CHECKS
        ]
    return rows


def format_tables(report: ValidationReport) -> str:
    """Damage curve and recovery per model, then the pooled AUC per scale and check."""
    lines = []
    for model in report.models:
        lines += [f"\n## {model.model_id} (base loss {model.base_loss:.4f})", "",
                  "| scale | loss ratio | best lr | best final loss | base best lr | base final loss | gap |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        lines += [
            f"| {s.damage_scale:g} | {s.loss_ratio:.3f} | {s.best_learning_rate:g} | {s.best_final_loss:.4f} | "
            f"{s.base_best_learning_rate:g} | {s.base_best_final_loss:.4f} | {s.gap:+.4f} |"
            for s in model.recovery_summary
        ]
    checks = list(WEIGHT_CHECKS)
    lines += ["", "## AUC per damage scale", "", "| scale | " + " | ".join(checks) + " |",
              "| --- |" + " --- |" * len(checks)]
    for scale in report.scales:
        condition = f"scale {scale:g}"
        values = {row.check: row.auc for row in report.aucs if row.condition == condition}
        lines.append(f"| {scale:g} | " + " | ".join(f"{values[check]:.2f}" for check in checks) + " |")
    return "\n".join(lines)


# --- Per model ---

def _attach_lora(model: torch.nn.Module) -> torch.nn.Module:
    if get_peft_model is None:
        raise RuntimeError("--lora needs peft installed")
    return get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=2 * LORA_RANK, target_modules="all-linear"))


def _recovery_run(
    model: torch.nn.Module,
    args: argparse.Namespace,
    train_batches: list[dict[str, torch.Tensor]],
    eval_batches: list[dict[str, torch.Tensor]],
    damage_scale: float | None,
    learning_rate: float,
) -> RecoveryRun:
    start_loss = eval_loss(model, eval_batches)
    trained = _attach_lora(model) if args.lora else model
    started = time.monotonic()
    max_seconds = args.finetune_hours * 3600 if args.finetune_hours is not None else None
    steps = finetune(trained, train_batches, learning_rate, args.finetune_steps, max_seconds)
    final_loss = eval_loss(trained, eval_batches)
    if args.lora:
        trained.unload()
    return RecoveryRun(damage_scale=damage_scale, learning_rate=learning_rate, start_loss=start_loss,
                       final_loss=final_loss, steps=steps, seconds=time.monotonic() - started)


def validate_model(model_id: str, configs: list[AugmentationConfig], texts: tuple[list[str], list[str]],
                   args: argparse.Namespace) -> ModelReport:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to("cuda")
    model.config.use_cache = False
    if not args.lora:
        model.gradient_checkpointing_enable()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eval_texts, train_texts = texts
    eval_batches = batches(tokenize(tokenizer, eval_texts, args.max_length), args.batch_size, pad_id)
    train_batches = batches(tokenize(tokenizer, train_texts, args.max_length), args.batch_size, pad_id)

    saved = snapshot(model, [name for name, param in model.named_parameters() if param.is_floating_point()])
    base_loss = eval_loss(model, eval_batches)
    clean_checks = run_weight_checks(weight_matrices(model))

    augmented: list[ScaleScores] = []
    for config in configs:
        targeted = set(targeted_parameter_names(model, config))
        config_saved = {name: tensor for name, tensor in saved.items() if name in targeted}
        for scale in args.scales:
            augment_at(model, config, scale, config_saved)
            loss = eval_loss(model, eval_batches)
            augmented.append(ScaleScores(
                config_seed=config.seed, damage_scale=scale, loss=loss, loss_ratio=loss / base_loss,
                bit_equal=bit_equal_fraction(float_parameters(model), saved),
                checks=run_weight_checks(weight_matrices(model)),
            ))
            print(f"{model_id} seed {config.seed} scale {scale:g}: loss ratio {loss / base_loss:.3f}", flush=True)
        restore(model, config_saved)

    recovery: list[RecoveryRun] = []
    for learning_rate in args.learning_rates:
        recovery.append(_recovery_run(model, args, train_batches, eval_batches, None, learning_rate))
        restore(model, saved)
        for scale in args.scales:
            augment_at(model, configs[0], scale, saved)
            recovery.append(_recovery_run(model, args, train_batches, eval_batches, scale, learning_rate))
            restore(model, saved)
            print(f"{model_id} recovery lr {learning_rate:g} scale {scale:g}: {recovery[-1].final_loss:.4f}", flush=True)

    first_config = {s.damage_scale: s.loss_ratio for s in augmented if s.config_seed == configs[0].seed}
    del model
    torch.cuda.empty_cache()
    return ModelReport(model_id=model_id, base_loss=base_loss, clean_checks=clean_checks, augmented=augmented,
                       recovery=recovery, recovery_summary=summarise_recovery(recovery, first_config))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    texts = split_texts(load_records(args.dataset), args.fields, args.eval_samples)
    configs = [draw_mixed_config(CONFIG_SEED_OFFSET + seed) for seed in range(args.seeds)]
    models = [validate_model(model_id, configs, texts, args) for model_id in args.models]
    report = ValidationReport(
        config_source=CONFIG_SOURCE, configs=configs, scales=args.scales, learning_rates=args.learning_rates,
        finetune_method="lora" if args.lora else "full", models=models, aucs=pooled_aucs(models, args.scales),
    )
    Path(args.output).write_text(report.model_dump_json(indent=2))
    print(format_tables(report))


if __name__ == "__main__":
    main()
