import os

from core.constants.credentials import RAYONLABS_HF_USERNAME  # noqa: F401  re-exported; defined once, env-configurable
from core.constants.network import NETUID


SUCCESS = "success"
ACCOUNT_ID = "account_id"
STAKE = "stake"
COLDKEY = "coldkey"


BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
DELETE_S3_AFTER_COMPLETE = True

VALI_CONFIG_PATH = "validator/assets/test_axolotl.yml"

# db stuff
NULL_ACCOUNT_ID = "00000000-0000-0000-0000-000000000000"


# api stuff should move this out to be shared by both miner and vali code?
START_TRAINING_ENDPOINT = "/start_training/"
START_TRAINING_IMAGE_ENDPOINT = "/start_training_image/"
START_TRAINING_GRPO_ENDPOINT = "/start_training_grpo/"
TRAINING_REPO_ENDPOINT = "/training_repo"

DEV_CONTENT_BASE_URL = "https://dev.content.gradients.io"
PROD_CONTENT_BASE_URL = "https://content.gradients.io"


# 241 is testnet
CONTENT_BASE_URL = DEV_CONTENT_BASE_URL if NETUID == 241 else PROD_CONTENT_BASE_URL

GET_RANDOM_DATASETS_ENDPOINT = f"{CONTENT_BASE_URL}/datasets/random"
GET_RANDOM_MODELS_ENDPOINT = f"{CONTENT_BASE_URL}/models/random"
GET_COLUMNS_FOR_DATASET_ENDPOINT = f"{CONTENT_BASE_URL}/dataset/{{dataset}}/columns/suggest"
GET_IMAGE_MODELS_ENDPOINT = f"{CONTENT_BASE_URL}/images/models"
# Continuous-SFT chunk data. Called with a `train_index` query param; the (stateless) content
# service maps it to a stage-1 chunk and returns fresh randomized train/test S3 URLs each call.
GET_CONTINUOUS_SFT_DATA_ENDPOINT = f"{CONTENT_BASE_URL}/continuous-sft-data"
# Latest Affine GRPO build: train and test files (rollouts, SFT traces, gold answers) at fresh presigned URLs per call.
# Optional `build_id` query param re-reads a specific build.
GET_AFFINE_GRPO_DATA_ENDPOINT = f"{CONTENT_BASE_URL}/affine-grpo-data"
# Latest verifiable maths GRPO build: train and test files of prompts with gold answers from many Hugging Face maths datasets,
# at fresh presigned URLs per call. Optional `build_id` query param re-reads a specific build.
GET_VERIFIABLE_GRPO_DATA_ENDPOINT = f"{CONTENT_BASE_URL}/verifiable-grpo-data"

GET_ALL_MODELS_ID = "model_id"

PROXY_TRAINING_IMAGE_ENDPOINT = "/v1/trainer/start_training"
MODEL_PREP_ENDPOINT = "/v1/trainer/model_prep"
MODEL_PREP_STATUS_ENDPOINT = "/v1/trainer/model_prep/{task_id}"
GET_GPU_AVAILABILITY_ENDPOINT = "/v1/trainer/get_gpu_availability"
TASK_DETAILS_ENDPOINT = "/v1/trainer/{task_id}"
GET_RECENT_TASKS_ENDPOINT = "/v1/trainer/get_recent_tasks"
CANCEL_TRAINING_ENDPOINT = "/v1/trainer/cancel_training"
PREPULL_IMAGES_ENDPOINT = "/v1/trainer/prepull_images"
# Header carrying the shared TRAINER_API_KEY on every validator -> trainer request.
TRAINER_AUTH_HEADER = "X-Trainer-Auth"

# Dstack API endpoints
DSTACK_RUNS_APPLY_ENDPOINT = "/api/project/{project}/runs/apply"
DSTACK_RUNS_GET_ENDPOINT = "/api/project/{project}/runs/get"
DSTACK_RUNS_STOP_ENDPOINT = "/api/project/{project}/runs/stop"
DSTACK_RUNS_DELETE_ENDPOINT = "/api/project/{project}/runs/delete"
DSTACK_RUNS_LIST_ENDPOINT = "/api/runs/list"
DSTACK_LOGS_POLL_ENDPOINT = "/api/project/{project}/logs/poll"
