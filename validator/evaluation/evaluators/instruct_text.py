import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from pydantic import TypeAdapter


# Allow torch.load for transformers 4.46+ security check
os.environ["TRANSFORMERS_ALLOW_TORCH_LOAD"] = "true"

import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import find_executable_batch_size
from axolotl.utils.dict import DictDefault
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from transformers import Trainer
from transformers import TrainingArguments

import core.constants as core_cst
import validator.evaluation.constants as eval_cst
from core.logging import get_logger
from core.models.dataset_models import TextDatasetType
from validator.evaluation.common import ProgressLoggerCallback
from validator.evaluation.common import _load_and_update_evaluation_config
from validator.evaluation.common import _log_dataset_and_model_info
from validator.evaluation.common import check_and_log_base_model_size
from validator.evaluation.common import eval_set_fingerprint
from validator.evaluation.common import load_finetuned_model
from validator.evaluation.common import load_model
from validator.evaluation.common import load_results_dict
from validator.evaluation.common import load_tokenizer
from validator.evaluation.common import log_memory_stats
from validator.evaluation.common import sanitize_tokenizer_for_models
from validator.evaluation.common import save_results_dict
from validator.evaluation.evaluation_logging import EvalProgress
from validator.evaluation.evaluation_logging import log_model_start
from validator.evaluation.model_checks import check_for_lora
from validator.evaluation.model_checks import model_is_a_finetune
from validator.evaluation.models import EvaluationArgs
from validator.infrastructure.service_constants import VALI_CONFIG_PATH


logger = get_logger(__name__)

try:
    from axolotl.utils.data import load_tokenized_prepared_datasets

    _USES_LEGACY_AXOLOTL_DATA_API = True
except ImportError:
    from axolotl.utils.data.sft import _load_tokenized_prepared_datasets as load_tokenized_prepared_datasets

    _USES_LEGACY_AXOLOTL_DATA_API = False


def _load_evaluation_dataset(evaluation_config: DictDefault, tokenizer: AutoTokenizer) -> Dataset:
    prepared_path = Path(evaluation_config.output_dir) / "prepared"
    if _USES_LEGACY_AXOLOTL_DATA_API:
        eval_dataset, _ = load_tokenized_prepared_datasets(tokenizer, evaluation_config, prepared_path)
    else:
        evaluation_config["dataset_prepared_path"] = str(prepared_path)
        eval_dataset, _ = load_tokenized_prepared_datasets(tokenizer, evaluation_config, split="train")

    original_length = len(eval_dataset)
    eval_dataset = [sample for sample in eval_dataset if any(label != -100 for label in sample["labels"])]
    filtered_length = len(eval_dataset)

    logger.info(f"Filtered out {original_length - filtered_length} samples with empty outputs")
    eval_dataset = sorted(eval_dataset, key=lambda x: len(x["input_ids"]))
    logger.info(f"Loaded evaluation dataset with {filtered_length} samples")
    return eval_dataset


def _max_eval_sequence_cap(tokenizer: AutoTokenizer, language_model: AutoModelForCausalLM) -> int:
    """Upper bound for eval sequence_len from model and tokenizer."""
    max_pos = getattr(language_model.config, "max_position_embeddings", None)
    if not isinstance(max_pos, int) or max_pos <= 0:
        max_pos = 131_072
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:
        return min(max_pos, tok_max)
    return max_pos


def _sequence_len_candidates(start: int, cap: int) -> list[int]:
    start, cap = int(start), int(cap)
    if start <= 0:
        start = 2048
    if cap <= 0:
        cap = 8192
    if start > cap:
        return [cap]
    out: list[int] = []
    s = start
    while True:
        if s not in out:
            out.append(s)
        if s >= cap:
            break
        nxt = min(s * 2, cap)
        if nxt <= s:
            break
        s = nxt
    return out


def _load_evaluation_dataset_with_sequence_retries(
    evaluation_config: DictDefault,
    tokenizer: AutoTokenizer,
    language_model: AutoModelForCausalLM,
) -> list:
    """
    Axolotl drops samples longer than sequence_len. If nothing survives, retry
    with larger sequence_len (cleared prepared cache) up to model limits.
    """
    prepared_path = Path(evaluation_config.output_dir) / "prepared"
    start_seq = int(evaluation_config.sequence_len)
    cap = _max_eval_sequence_cap(tokenizer, language_model)
    candidates = _sequence_len_candidates(start_seq, cap)
    logger.info(f"Eval sequence_len candidates (start={start_seq}, cap={cap}): {candidates}")

    last_dataset: list = []
    for seq_len in candidates:
        evaluation_config.sequence_len = seq_len
        if prepared_path.exists():
            shutil.rmtree(prepared_path, ignore_errors=True)
        last_dataset = _load_evaluation_dataset(evaluation_config, tokenizer)
        if len(last_dataset) > 0:
            logger.info(f"Using sequence_len={seq_len} with {len(last_dataset)} evaluation samples")
            return last_dataset
        logger.warning(
            f"No eval samples after tokenization at sequence_len={seq_len}; "
            f"retrying with a larger sequence_len if available"
        )

    raise ValueError(
        f"No evaluation samples after trying sequence_len values {candidates} "
        f"(all rows likely exceed cap {cap} or have empty trainable labels)"
    )


def _collate_evaluation_batch(batch: list[dict[str, list[int]]], tokenizer: AutoTokenizer) -> dict[str, torch.Tensor]:
    input_ids = [torch.tensor(item["input_ids"]) for item in batch]
    attention_mask = [torch.tensor(item["attention_mask"]) for item in batch]
    labels = [torch.tensor(item["labels"]) for item in batch]

    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _instruct_eval_set_fingerprint(eval_dataset: list) -> str:
    """Fingerprint the tokenized eval set in its final, post-filter, post-sort order."""
    return eval_set_fingerprint(
        np.asarray(sample["input_ids"], dtype=np.int64).tobytes()
        + b"|"
        + np.asarray(sample["labels"], dtype=np.int64).tobytes()
        for sample in eval_dataset
    )


def _compute_per_example_losses(
    language_model: AutoModelForCausalLM,
    eval_dataset: list,
    tokenizer: AutoTokenizer,
    batch_size: int,
) -> list[float]:
    """Cross-entropy per eval example, token-averaged within each example.

    Matches what the reported eval_loss aggregates: per_device_eval_batch_size is pinned to 1
    (test_axolotl.yml sets starting_batch_size: 1 and find_executable_batch_size only shrinks), so
    HF's eval_loss is a flat mean over examples of exactly this quantity. That identity is asserted
    by the caller and is the only check available on code that cannot be run outside the eval image.

    Iterates eval_dataset in its given order, so index i here is index i of the fingerprint.
    """
    language_model.eval()
    losses: list[float] = []
    # Chunk CE over sequence positions so we never hold a full seq×vocab fp32 logits copy on top
    # of the 70B bf16 weights (multi-GPU evals were OOMing / fragmenting on the longest examples).
    ce_chunk_size = eval_cst.PER_EXAMPLE_LOSS_CE_CHUNK_SIZE
    progress = EvalProgress(len(eval_dataset), "instruct per-example", eval_cst.EVAL_PROGRESS_LOG_SECONDS, "eval_loss", logger)
    finite_sum = 0.0
    finite_count = 0

    for start in range(0, len(eval_dataset), batch_size):
        batch = eval_dataset[start : start + batch_size]
        collated = _collate_evaluation_batch(batch, tokenizer)
        input_ids = collated["input_ids"].cuda()
        attention_mask = collated["attention_mask"].cuda()
        labels = collated["labels"].cuda()

        with torch.no_grad():
            logits = language_model(input_ids=input_ids, attention_mask=attention_mask).logits
            # Next-token prediction: position t predicts label t+1.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            del logits

            batch_size_actual, seq_len, vocab = shift_logits.shape
            per_token = shift_logits.new_empty(batch_size_actual, seq_len, dtype=torch.float32)
            for pos in range(0, seq_len, ce_chunk_size):
                end = min(pos + ce_chunk_size, seq_len)
                chunk_logits = shift_logits[:, pos:end, :].reshape(-1, vocab).float()
                chunk_labels = shift_labels[:, pos:end].reshape(-1)
                per_token[:, pos:end] = F.cross_entropy(
                    chunk_logits,
                    chunk_labels,
                    ignore_index=-100,
                    reduction="none",
                ).view(batch_size_actual, -1)
                del chunk_logits

            del shift_logits
            supervised = (shift_labels != -100).float()
            summed = (per_token * supervised).sum(dim=1)
            # Denominator is the SHIFTED supervised-token count. Trainer.prediction_step takes
            # outputs.loss, i.e. ForCausalLMLoss with num_items_in_batch=None, which means-reduces
            # over non-ignored labels AFTER the shift. Verified directly against ForCausalLMLoss:
            # the unshifted count is wrong by n/(n-1) on any example whose first token is
            # supervised, which is every row of a completion-only dataset - enough to make the
            # mean-vs-eval_loss check fire permanently and stop being a signal.
            token_counts = supervised.sum(dim=1)
            # No supervised tokens means no comparable loss; NaN so the pairing drops it rather
            # than dividing by zero. _load_evaluation_dataset already filters these out.
            per_example = torch.where(token_counts > 0, summed / token_counts, torch.full_like(summed, float("nan")))
            batch_losses = per_example.tolist()
            losses.extend(batch_losses)
            del shift_labels, per_token, supervised, summed, token_counts, per_example
        finite = [loss for loss in batch_losses if math.isfinite(loss)]
        finite_sum += sum(finite)
        finite_count += len(finite)
        progress.update(len(batch), finite_sum / finite_count if finite_count else None)
    progress.finish(finite_sum / finite_count if finite_count else None)

    # No empty_cache() in this loop. Batch size is pinned to 1, so it would fire once per example -
    # roughly a thousand times per repo - and each call synchronises the device and hands blocks
    # back to the driver, forcing reallocation every iteration. The cost lands against
    # EVAL_BASILICA_TIMEOUT, and a timeout fails the whole eval batch rather than just dropping the
    # optional vector this pass produces.
    return losses


def _calculate_instruct_kl_divergence(
    base_model: AutoModelForCausalLM,
    finetuned_model: AutoModelForCausalLM,
    eval_dataset: list,
    tokenizer: AutoTokenizer,
    batch_size: int,
) -> float:
    """
    Mean per-token KL(finetuned || base) over the trainable (label != -100) positions of the
    instruct eval set. Used to weight the eval loss when a task was trained with a KL term.
    """
    base_model.eval()
    finetuned_model.eval()

    total_kl = 0.0
    total_tokens = 0
    progress = EvalProgress(len(eval_dataset), "instruct kl", eval_cst.EVAL_PROGRESS_LOG_SECONDS, "kl", logger)
    for i in range(0, len(eval_dataset), batch_size):
        batch = eval_dataset[i : i + batch_size]
        collated = _collate_evaluation_batch(batch, tokenizer)
        input_ids = collated["input_ids"].cuda()
        attention_mask = collated["attention_mask"].cuda()
        labels = collated["labels"].cuda()

        with torch.no_grad():
            base_logits = base_model(input_ids=input_ids, attention_mask=attention_mask).logits
            finetuned_logits = finetuned_model(input_ids=input_ids, attention_mask=attention_mask).logits

            base_log_probs = F.log_softmax(base_logits, dim=-1)
            finetuned_log_probs = F.log_softmax(finetuned_logits, dim=-1)
            finetuned_probs = finetuned_log_probs.exp()

            # KL(finetuned || base) per position, summed over vocab
            kl_per_token = (finetuned_probs * (finetuned_log_probs - base_log_probs)).sum(dim=-1)
            mask = (labels != -100).float()

            total_kl += (kl_per_token * mask).sum().item()
            total_tokens += int(mask.sum().item())

        torch.cuda.empty_cache()
        progress.update(len(batch), total_kl / total_tokens if total_tokens else None)
    progress.finish(total_kl / total_tokens if total_tokens else None)

    if total_tokens == 0:
        logger.warning("No trainable tokens found for KL divergence calculation; returning 0.0")
        return 0.0

    avg_kl = total_kl / total_tokens
    logger.info(f"Instruct KL divergence: {avg_kl:.6f} over {total_tokens} tokens")
    return avg_kl


def evaluate_instruct_text_model(
    evaluation_config: DictDefault,
    language_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_model: AutoModelForCausalLM | None = None,
    kl_coef: float | None = None,
) -> dict[str, float | list[float] | str]:
    evaluation_config.tokenizer_config = tokenizer.name_or_path
    logger.info(f"Config: {evaluation_config}")

    eval_dataset = _load_evaluation_dataset_with_sequence_retries(
        evaluation_config, tokenizer, language_model
    )

    _log_dataset_and_model_info(eval_dataset, language_model, tokenizer)

    def custom_data_collator(features):
        return _collate_evaluation_batch(features, tokenizer)

    @find_executable_batch_size(starting_batch_size=evaluation_config.starting_batch_size)
    def evaluate_with_batch_size(batch_size):
        training_args = TrainingArguments(
            output_dir=evaluation_config.output_dir,
            per_device_eval_batch_size=batch_size,
            report_to="none",
            bf16=True,
        )

        progress_callback = ProgressLoggerCallback(
            log_interval_seconds=evaluation_config.log_interval_seconds, stage="instruct eval"
        )
        trainer = Trainer(
            model=language_model,
            args=training_args,
            processing_class=tokenizer,
            eval_dataset=eval_dataset,
            data_collator=custom_data_collator,
            callbacks=[progress_callback],
        )
        progress_callback.attach(trainer)

        eval_results = trainer.evaluate()
        return eval_results

    eval_results = evaluate_with_batch_size()
    logger.info(f"Final evaluation results: {eval_results}")
    eval_loss = eval_results["eval_loss"]
    evaluation_results = {
        "eval_loss": eval_loss,
    }

    # Per-example vector for the paired boss-round comparison. eval_loss is unchanged and remains
    # the ranking metric; this is carried alongside it. Costs a second pass over the eval set, so
    # it is only computed when the validator asked for it (boss-round tasks).
    emit_per_example = os.environ.get(core_cst.EMIT_PER_EXAMPLE_LOSSES_ENV) == "1"
    per_example_losses: list[float] = []
    per_example_losses_failed = False
    if emit_per_example:
        # Isolated: this is an optional add-on running after the trainer has already produced
        # eval_loss. An OOM or a tokenizer edge case here must not discard a completed GPU
        # evaluation - the caller's except would record the repo as failed and hand the task away.
        try:
            per_example_losses = _compute_per_example_losses(
                language_model=language_model,
                eval_dataset=eval_dataset,
                tokenizer=tokenizer,
                batch_size=eval_cst.PER_EXAMPLE_LOSS_BATCH_SIZE,
            )
            _warn_if_per_example_mean_diverges(per_example_losses, eval_loss)
        except Exception as e:
            # Visible to the validator: without this flag the vector simply vanishes and the boss
            # round silently falls back to the scalar 1% margin, looking identical to "never emitted".
            logger.error(
                "Per-example loss extraction FAILED after eval_loss was computed; "
                "boss-round paired comparison will be unavailable for this repo: %s",
                e,
                exc_info=True,
            )
            per_example_losses = []
            per_example_losses_failed = True

    # When the task was trained with a KL term, weight the eval loss by the KL divergence
    # against the base model so the ranking metric rewards staying close to the base.
    if base_model is not None and kl_coef:
        kl_divergence = _calculate_instruct_kl_divergence(
            base_model=base_model,
            finetuned_model=language_model,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            batch_size=eval_cst.GRPO_KL_BATCH_SIZE,
        )
        weighted_loss = eval_loss + kl_coef * kl_divergence
        logger.info(
            f"KL-weighted eval loss: {eval_loss:.6f} + {kl_coef} * {kl_divergence:.6f} = {weighted_loss:.6f}"
        )
        evaluation_results["eval_loss"] = weighted_loss
        evaluation_results["eval_loss_raw"] = eval_loss
        evaluation_results["kl_divergence"] = kl_divergence
        # The per-example vector stays RAW cross-entropy and is deliberately NOT shifted by the KL
        # penalty. A constant offset would hand the paired test a fake result: every example moves
        # the same way, so if the offset exceeds the tie dead zone the challenger "wins" 100% of
        # examples with a bootstrap bound of 1.0 on no per-example evidence at all. The premise of
        # the paired test is that example difficulty cancels and the remaining spread is evidence;
        # a constant has no spread. The KL penalty is applied instead as a separate scalar gate on
        # test_loss in _resolve_boss_round_task_winner, where it belongs.

    if emit_per_example and not per_example_losses_failed:
        evaluation_results["per_example_losses"] = per_example_losses
        evaluation_results["eval_set_fingerprint"] = _instruct_eval_set_fingerprint(eval_dataset)
    elif per_example_losses_failed:
        evaluation_results["per_example_losses_failed"] = True

    return evaluation_results


def _read_eval_gpu() -> dict | None:
    """The GPU this evaluation ran on (QuantEvalGpu fields: name and SM count; no SKU check), or None without CUDA."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {"name": props.name, "sm_count": props.multi_processor_count}


def _warn_if_per_example_mean_diverges(per_example_losses: list[float], eval_loss: float) -> None:
    """The vector must average to the scalar the trainer reported.

    This is the only correctness check available on code that cannot run outside the eval image,
    and it is exact rather than approximate because eval batch size is pinned to 1. Logged rather
    than raised: a divergence means the vector is untrustworthy, not that the task should fail, and
    the boss-round comparison already refuses to pair anything it cannot line up.
    """
    finite = [loss for loss in per_example_losses if math.isfinite(loss)]
    if not finite:
        logger.error("PER_EXAMPLE_LOSSES: no finite values computed - the paired comparison will have nothing to use")
        return

    mean_loss = sum(finite) / len(finite)
    if not math.isclose(mean_loss, eval_loss, rel_tol=1e-3, abs_tol=1e-4):
        logger.error(
            f"PER_EXAMPLE_LOSSES MISMATCH: mean of {len(finite)} per-example losses is {mean_loss:.8f} "
            f"but the trainer reported eval_loss={eval_loss:.8f}. The vector does not measure the same "
            f"quantity as the scalar - do not trust boss-round verdicts built on it."
        )
    else:
        logger.info(f"PER_EXAMPLE_LOSSES: {len(finite)} values, mean {mean_loss:.8f} matches eval_loss {eval_loss:.8f}")


def evaluate_finetuned_model(
    evaluation_args: EvaluationArgs,
    finetuned_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_model: AutoModelForCausalLM | None = None,
    kl_coef: float | None = None,
) -> dict[str, float | list[float] | str]:
    evaluation_config = _load_and_update_evaluation_config(
        evaluation_args=evaluation_args, finetuned_model=finetuned_model, config_path=VALI_CONFIG_PATH
    )
    return evaluate_instruct_text_model(
        evaluation_config, finetuned_model, tokenizer, base_model=base_model, kl_coef=kl_coef
    )


def evaluate_repo(evaluation_args: EvaluationArgs) -> None:
    """Evaluate a single model repository and save results directly to file."""
    results_dict = load_results_dict()
    repo = evaluation_args.repo

    # Skip if duplicate
    if repo in results_dict:
        logger.info(f"Skipping {repo} as it's already evaluated")
        return

    # Continuous-SFT pins tokenizer + chat template to the lineage seed (the carried base is the
    # previous winner); non-continuous tasks fall back to original_model.
    tokenizer_source = os.environ.get(core_cst.CONTINUOUS_SFT_TOKENIZER_REPO_ENV) or evaluation_args.original_model
    tokenizer = load_tokenizer(tokenizer_source)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # KL weighting is opt-in per task, signalled via container env vars.
    use_kl = os.environ.get(core_cst.USE_KL_ENV) == "1"
    kl_coef_env = os.environ.get(core_cst.KL_COEF_ENV)
    kl_coef = float(kl_coef_env) if kl_coef_env else None

    try:
        if check_for_lora(repo):
            logger.info("LoRA adapter detected. Loading as with Peft")
            finetuned_model = load_finetuned_model(repo)
            is_finetune = True
        else:
            logger.info("No LoRA adapter detected. Loading full model")
            finetuned_model = load_model(repo, is_base_model=False)
            try:
                is_finetune = model_is_a_finetune(evaluation_args.original_model, finetuned_model)
            except Exception as e:
                logger.info(f"Problem with detection of finetune for {repo}: {e}")
                logger.info("Assuming False")
                is_finetune = False
        log_memory_stats()
        finetuned_model.eval()

        base_model = None
        if use_kl and kl_coef:
            logger.info(f"KL weighting enabled (kl_coef={kl_coef}); loading base model {evaluation_args.original_model}")
            base_model = load_model(evaluation_args.original_model, is_base_model=True)
            base_model.eval()
            tokenizer = sanitize_tokenizer_for_models(tokenizer, finetuned_model, base_model)
        else:
            tokenizer = sanitize_tokenizer_for_models(tokenizer, finetuned_model)

        results = evaluate_finetuned_model(
            evaluation_args=evaluation_args,
            finetuned_model=finetuned_model,
            tokenizer=tokenizer,
            base_model=base_model,
            kl_coef=kl_coef,
        )
        results["is_finetune"] = is_finetune
        results_dict[repo] = results
    except Exception as e:
        logger.error(f"Error evaluating {repo}: {e}", exc_info=True)
        results_dict[repo] = str(e)
    finally:
        save_results_dict(results_dict, repo)
        log_memory_stats()


def main():
    logger.info("=== INSTRUCT TEXT EVALUATION SCRIPT STARTING ===")
    dataset = os.environ.get("DATASET")
    dataset_url = os.environ.get("DATASET_URL")
    original_model = os.environ.get("ORIGINAL_MODEL")
    dataset_type_str = os.environ.get("DATASET_TYPE", "")
    file_format_str = os.environ.get("FILE_FORMAT")
    models_str = os.environ.get("MODELS", "")  # Comma-separated list of LoRA repos

    if not dataset and dataset_url:
        parsed_name = os.path.basename(dataset_url.split("?")[0]) or "dataset.json"
        dataset = os.path.join(tempfile.gettempdir(), parsed_name)
        urllib.request.urlretrieve(dataset_url, dataset)
        logger.info(f"Downloaded dataset from DATASET_URL to {dataset}")

    if not all([dataset, original_model, file_format_str, models_str]):
        logger.error("Missing required environment variables.")
        exit(1)

    model_adapter = TypeAdapter(TextDatasetType)
    dataset_type = model_adapter.validate_python(json.loads(dataset_type_str))

    repos = [m.strip() for m in models_str.split(",") if m.strip()]

    for index, repo in enumerate(repos, start=1):
        log_model_start(logger, index, len(repos), repo)
        try:
            evaluation_args = EvaluationArgs(
                dataset=dataset, original_model=original_model, dataset_type=dataset_type, file_format=file_format_str, repo=repo
            )

            # Launching subprocess to purge memory: https://github.com/huggingface/transformers/issues/26571
            subprocess.run(
                [
                    "python",
                    "-m",
                    "validator.evaluation.evaluators.single_instruct_text",
                    evaluation_args.model_dump_json(),
                ],
                check=True,
            )
            logger.info(f"Subprocess completed for {repo}")
        except subprocess.CalledProcessError as e:
            logger.error(f"Error running subprocess for {repo}: {e}")
    try:
        check_and_log_base_model_size(original_model)
    except Exception as e:
        logger.error(f"Error checking and logging base model size: {e}")

    logger.info("=== INSTRUCT TEXT EVALUATION SCRIPT COMPLETED ===")


if __name__ == "__main__":
    main()
