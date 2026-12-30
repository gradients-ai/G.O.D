import os
import subprocess
import tempfile
import time
import urllib.request


# Allow torch.load for transformers 4.46+ security check
os.environ["TRANSFORMERS_ALLOW_TORCH_LOAD"] = "true"

from accelerate.utils import find_executable_batch_size
from axolotl.utils.dict import DictDefault
from datasets import Dataset
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from trl import GRPOConfig
from trl import GRPOTrainer

import validator.evaluation.constants as cst
from core.logging import get_logger
from core.models.dataset_models import GrpoDatasetType
from validator.evaluation.common import ProgressLoggerCallback
from validator.evaluation.common import _load_and_update_evaluation_config
from validator.evaluation.common import _log_dataset_and_model_info
from validator.evaluation.common import check_and_log_base_model_size
from validator.evaluation.common import load_finetuned_model
from validator.evaluation.common import load_model
from validator.evaluation.common import load_results_dict
from validator.evaluation.common import load_tokenizer
from validator.evaluation.common import log_memory_stats
from validator.evaluation.common import sanitize_tokenizer_for_models
from validator.evaluation.common import save_results_dict
from validator.evaluation.dataset_utils import build_dummy_train_dataset
from validator.evaluation.evaluation_logging import log_model_start
from validator.evaluation.grpo_rewards import build_trl_reward_wrappers
from validator.evaluation.grpo_rewards import load_reward_functions
from validator.evaluation.grpo_rewards import parse_extra_data
from validator.evaluation.model_checks import check_for_lora
from validator.evaluation.model_checks import model_is_a_finetune
from validator.evaluation.models import EvaluationArgs
from validator.infrastructure.service_constants import VALI_CONFIG_PATH
from validator.tasks.datasets.constants import STANDARD_GRPO_EXTRA_COLUMN
from validator.tasks.models import refuse_within_batch_grpo


logger = get_logger(__name__)


def _adapt_grpo_columns_to_trl(dataset: Dataset, dataset_type: GrpoDatasetType) -> Dataset:
    """
    Transform a GRPO dataset to match trl's expected column names.

    Args:
        dataset: Hugging Face dataset object
        dataset_type: GrpoDatasetType with field mappings
    """
    logger.info("Adapting GRPO columns to standard format")

    column_mapping = {
        dataset_type.field_prompt: cst.TRL_GRPO_FIELD_PROMPT,
    }

    if dataset_type.extra_column:
        column_mapping[dataset_type.extra_column] = STANDARD_GRPO_EXTRA_COLUMN
    for src_col, dst_col in column_mapping.items():
        if src_col in dataset.column_names and src_col != dst_col:
            dataset = dataset.rename_column(src_col, dst_col)

    return dataset


def evaluate_grpo_model(
    evaluation_config: DictDefault,
    finetuned_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    evaluation_args: EvaluationArgs,
) -> dict[str, float]:
    evaluation_config.tokenizer_config = tokenizer.name_or_path
    logger.info(f"Config: {evaluation_config}")

    data_files = evaluation_config.datasets[0].get("data_files", [evaluation_config.datasets[0]["path"]])
    eval_dataset = load_dataset("json", data_files=data_files, split="train")

    eval_dataset = _adapt_grpo_columns_to_trl(eval_dataset, evaluation_args.dataset_type)

    _log_dataset_and_model_info(eval_dataset, finetuned_model, tokenizer)

    sample_data = eval_dataset.to_list()[:10] if len(eval_dataset) > 0 else None
    loaded_functions = load_reward_functions(evaluation_args.dataset_type.reward_functions, sample_data)
    reward_func_names = [function.name for function in loaded_functions]
    reward_weights = [function.weight for function in loaded_functions]

    has_extra_column = evaluation_args.dataset_type.extra_column and STANDARD_GRPO_EXTRA_COLUMN in eval_dataset.column_names
    extra_column_data = eval_dataset[STANDARD_GRPO_EXTRA_COLUMN] if has_extra_column else None
    if extra_column_data is not None:
        extra_column_data = parse_extra_data(extra_column_data)

    trl_rewards = build_trl_reward_wrappers(loaded_functions, has_extra_column=bool(has_extra_column))
    captured_rewards = trl_rewards.captured_rewards
    raw_rewards = trl_rewards.raw_rewards
    wrapped_reward_funcs = trl_rewards.wrappers

    def running_reward() -> float | None:
        """The total average weighted reward so far, from the rewards the wrappers already captured."""
        means = [sum(values) / len(values) for values in captured_rewards.values() if values]
        return sum(means) if means else None

    @find_executable_batch_size(starting_batch_size=cst.GRPO_INITIAL_BATCH_SIZE)
    def evaluate_grpo_with_batch_size(batch_size):
        num_generations = max(2, cst.GRPO_DEFAULT_NUM_GENERATIONS)  # Ensure minimum of 2
        # Reduce generations if needed, but never below 2
        while batch_size < num_generations and num_generations > 2:
            num_generations = num_generations // 2
        logger.info(f"Using {num_generations} generations per prompt")
        training_args = GRPOConfig(
            output_dir=evaluation_config.output_dir,
            per_device_eval_batch_size=batch_size,
            report_to="none",
            bf16=True,
            beta=0.0,
            num_generations=num_generations,
        )
        progress_callback = ProgressLoggerCallback(
            log_interval_seconds=evaluation_config.log_interval_seconds,
            stage="grpo eval",
            metric="reward",
            running_value=running_reward,
        )
        grpo_trainer = GRPOTrainer(
            model=finetuned_model,
            reward_funcs=wrapped_reward_funcs,
            args=training_args,
            train_dataset=build_dummy_train_dataset(eval_dataset),
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            callbacks=[progress_callback],
        )

        results = grpo_trainer.evaluate()
        return results

    eval_results = evaluate_grpo_with_batch_size()
    logger.info(f"Final GRPO evaluation results: {eval_results}")

    final_weighted_rewards = {}
    final_raw_rewards = {}

    logger.info("🎯 FINAL REWARD STATISTICS:")
    for name, captured_reward_list in captured_rewards.items():
        if captured_reward_list:
            final_weighted_rewards[name] = sum(captured_reward_list) / len(captured_reward_list)
            raw_reward_list = raw_rewards.get(name, [])
            final_raw_rewards[name] = sum(raw_reward_list) / len(raw_reward_list) if raw_reward_list else 0

            logger.info(
                f"🏆 {name}: avg_raw={final_raw_rewards[name]:.4f}, avg_weighted={final_weighted_rewards[name]:.4f}, "
                f"samples={len(captured_reward_list)}"
            )

    total_avg_reward = sum(final_weighted_rewards.values())
    logger.info(f"🎯 TOTAL AVERAGE WEIGHTED REWARD: {total_avg_reward:.4f}")

    # Create weights mapping for normalization function
    weights_mapping = {}
    for name, weight in zip(reward_func_names, reward_weights):
        weights_mapping[name] = weight

    evaluation_results = {
        "eval_loss": total_avg_reward - eval_results.get("eval_loss", 0.0),
        "final_weighted_rewards": final_weighted_rewards,
        "final_raw_rewards": final_raw_rewards,
        "total_avg_reward": total_avg_reward,
        "weights": weights_mapping,
    }
    return evaluation_results


def evaluate_finetuned_grpo_model(
    evaluation_args: EvaluationArgs,
    finetuned_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
) -> dict[str, float]:
    evaluation_config = _load_and_update_evaluation_config(
        evaluation_args=evaluation_args, finetuned_model=finetuned_model, config_path=VALI_CONFIG_PATH
    )
    return evaluate_grpo_model(evaluation_config, finetuned_model, tokenizer, evaluation_args)


def evaluate_grpo_repo(evaluation_args: EvaluationArgs) -> None:
    """Evaluate a single model repository and save results directly to file."""
    results_dict = load_results_dict()
    repo = evaluation_args.repo

    # Skip if duplicate
    if repo in results_dict:
        logger.info(f"Skipping {repo} as it's already evaluated")
        return

    try:
        tokenizer = load_tokenizer(evaluation_args.original_model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
    except Exception as e:
        logger.error(f"Failed to load tokenizer: {e}", exc_info=True)
        raise

    try:
        has_lora = check_for_lora(repo)

        if has_lora:
            finetuned_model = load_finetuned_model(repo)
            is_finetune = True
        else:
            finetuned_model = load_model(repo, is_base_model=False)
            try:
                is_finetune = model_is_a_finetune(evaluation_args.original_model, finetuned_model)
            except Exception as e:
                logger.info(f"Problem with detection of finetune for {repo}: {e}")
                logger.info("Assuming False")
                is_finetune = False
        log_memory_stats()
        finetuned_model.eval()
        tokenizer = sanitize_tokenizer_for_models(tokenizer, finetuned_model)

        results = evaluate_finetuned_grpo_model(
            evaluation_args=evaluation_args,
            finetuned_model=finetuned_model,
            tokenizer=tokenizer,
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
    dataset = os.environ.get("DATASET")
    dataset_url = os.environ.get("DATASET_URL")
    original_model = os.environ.get("ORIGINAL_MODEL")
    dataset_type_str = os.environ.get("DATASET_TYPE", "")
    file_format_str = os.environ.get("FILE_FORMAT")
    models_str = os.environ.get("MODELS", "")
    if dataset_type_str:
        # Last line of defence: a task with rollout or SFT columns is never scored here, even if a dispatcher sends it.
        refuse_within_batch_grpo(GrpoDatasetType.model_validate_json(dataset_type_str))
    if not dataset and dataset_url:
        parsed_name = os.path.basename(dataset_url.split("?")[0]) or "dataset.json"
        dataset = os.path.join(tempfile.gettempdir(), parsed_name)
        urllib.request.urlretrieve(dataset_url, dataset)
        logger.info(f"Downloaded dataset from DATASET_URL to {dataset}")

    if not all([dataset, original_model, file_format_str, models_str]):
        logger.error("Missing required environment variables.")
        exit(1)

    repos = [m.strip() for m in models_str.split(",") if m.strip()]

    timeout_seconds = 18_000

    for index, repo in enumerate(repos, start=1):
        log_model_start(logger, index, len(repos), repo)
        try:
            evaluation_args = EvaluationArgs(
                dataset=dataset,
                original_model=original_model,
                dataset_type=dataset_type_str,
                file_format=file_format_str,
                repo=repo,
            )

            max_retries = 3
            retry_count = 0
            while retry_count < max_retries:
                try:
                    start_time = time.monotonic()
                    # Launching subprocess to purge memory
                    subprocess.run(
                        ["python", "-m", "validator.evaluation.evaluators.single_grpo", evaluation_args.model_dump_json()],
                        check=True,
                        timeout=timeout_seconds,
                    )
                    elapsed = time.monotonic() - start_time
                    logger.info(f"GRPO subprocess completed for {repo} in {elapsed:.2f} seconds")
                    break
                except subprocess.TimeoutExpired:
                    retry_count += 1
                    logger.warning(f"GRPO subprocess timed out for {repo} (attempt {retry_count}/{max_retries})")
                    if retry_count == max_retries:
                        logger.error(f"Max retries reached for GRPO evaluation of {repo}")
                        raise

            # Now run KL divergence calculation in separate subprocess
            logger.info(f"Starting KL divergence calculation for {repo}")
            subprocess.run(
                ["python", "-m", "validator.evaluation.evaluators.single_kl_divergence", evaluation_args.model_dump_json()],
                check=True,
                timeout=timeout_seconds,
            )

        except subprocess.CalledProcessError as e:
            logger.error(f"Error running GRPO subprocess for {repo}: {e}")
    try:
        check_and_log_base_model_size(original_model)
    except Exception as e:
        logger.error(f"Error checking and logging base model size: {e}")

    logger.info("=== GRPO EVALUATION SCRIPT COMPLETED ===")


if __name__ == "__main__":
    main()
