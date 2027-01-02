from dataclasses import dataclass


@dataclass
class BaseConfig:
    wallet_name: str
    hotkey_name: str
    subtensor_network: str
    netuid: int
    env: str
    subtensor_address: str | None


@dataclass
class MinerConfig(BaseConfig):
    min_stake_threshold: str
    refresh_nodes: bool


@dataclass
class ValidatorConfig(BaseConfig):
    s3_compatible_endpoint: str
    s3_compatible_access_key: str
    s3_compatible_secret_key: str
    s3_bucket_name: str
    frontend_api_key: str
    trainer_api_key: str
    validator_port: str
    set_metagraph_weights: bool
    validator_port: str
    postgres_user: str | None = None
    postgres_password: str | None = None
    postgres_db: str | None = None
    postgres_host: str | None = None
    postgres_port: str | None = None
    gpu_server: str | None = None
    localhost: bool = False
    env_file: str = ".vali.env"
    hf_datasets_trust_remote_code = False
    s3_region: str = "us-east-1"
    refresh_nodes: bool = True
    database_url: str | None = None
    postgres_profile: str = "default"
    discord_webhook: str | None = None
    # The image build box (ops/image_builder/), required: training images are built there, never on the trainers.
    image_build_woodpecker_url: str | None = None
    image_build_woodpecker_token: str | None = None
    image_build_woodpecker_repo_id: str | None = None
    image_build_snapshot_repo: str | None = None
    image_build_snapshot_token: str | None = None
    image_build_registry: str | None = None
    image_build_registry_username: str | None = None
    image_build_registry_password: str | None = None
    # The Cascade tournament: the local copy of round 1's MCQ term's harder source (ops/tools/benchmarks/supergpqa.py,
    # checked by sha256 before the pools are drawn); None leaves it unset and the Cascade pool draw holds.
    side_supergpqa_path: str | None = None


@dataclass
class TrainerConfig:
    wandb_token: str
    huggingface_username: str
    huggingface_token: str
    s3_compatible_endpoint: str
    s3_compatible_access_key: str
    s3_compatible_secret_key: str
    trainer_api_key: str
    orchestrator_ips: str
    s3_region: str = "us-east-1"
    quant_decode_work_root: str | None = None
    # Read-only login to the image build box's registry, to pull each job's image.
    image_registry_username: str | None = None
    image_registry_password: str | None = None


@dataclass
class AuditorConfig(BaseConfig): ...
