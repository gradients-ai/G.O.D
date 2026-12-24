# Image for validator/evaluation/evaluators/grpo_absolute.py.
# Scores GRPO submissions on their own: vLLM generation, then the task's reward functions.
# Build manually:
#   docker build -f ops/docker/grpo-evaluator.dockerfile -t gradientsio/grpo-evaluator:basilica .

# CUDA 13.0 user space to match torch 2.13.0+cu130, as the quant evaluator image. Host drivers older than 580 need
# the image's /usr/local/cuda/compat libraries (forward compatibility).
FROM nvidia/cuda:13.0.2-base-ubuntu24.04

WORKDIR /app

# gcc, libc6-dev and python3-dev are for Triton, which builds its CUDA launcher stub with the host cc at the first
# kernel launch (see quant-evaluator.dockerfile).
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev git libnuma1 \
        gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY ops/docker/requirements/grpo-evaluator.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN pip install --no-cache-dir --no-deps .

# FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which the image lacks; grpo_vllm also sets it in-process.
ENV VLLM_USE_FLASHINFER_SAMPLER=0

# Catch dependency skew at build time, before a deployment spends GPU time discovering it: the engine, the merge
# stack, and every library a stored reward function imports.
RUN python -c "import vllm; assert vllm.__version__ == '0.31.0', vllm.__version__; \
import peft, math_verify, textstat, langcheck, detoxify; \
import validator.evaluation.grpo_vllm, validator.evaluation.evaluators.single_grpo_absolute, \
validator.evaluation.evaluators.grpo_engine_shard, validator.evaluation.evaluators.grpo_absolute; \
from vllm.sampling_params import RequestOutputKind; RequestOutputKind.DELTA"
# The math reward function grades a known pair in this image, so a broken math-verify fails the build.
RUN python -c "from validator.tasks.rewards.math_answer import math_boxed_answer_reward as f; \
assert f(['so \\\\boxed{4}'], extra_data=[{'answer': '4'}]) == [1.0]"
RUN cc --version >/dev/null && python -c "import os, sysconfig; \
assert os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')), 'Python.h missing'"

# The side tournament's embedding scan (ops/tools/side_tournament/scan_embed.py, validator/side_tournament/embed_job.py) runs
# on this image: it needs only torch and transformers, which are above, and the repo copied in. The embedder weights
# (PLACEHOLDER BAAI/bge-m3, D5) are downloaded at run time through the pod's HF env, not baked in.
RUN python -c "import ops.tools.side_tournament.scan_embed as m; assert m.TransformersEmbedder and m.run_job"

ENV MODELS=""
ENV ORIGINAL_MODEL=""
ENV DATASET_URL=""

RUN mkdir /aplp
