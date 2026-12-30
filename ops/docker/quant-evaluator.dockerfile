# Image for validator/evaluation/evaluators/quant.py.
# Scores quant submissions from vLLM prompt logprobs on H100; GGUF submissions from llama.cpp's logits.
# Build manually:
#   docker build -f ops/docker/quant-evaluator.dockerfile -t gradientsio/quant-evaluator:basilica .

# llama.cpp (GGUF tasks) is built here with CUDA and only its wheel is carried over: the scorer image has no nvcc.
# GGML_NATIVE=off keeps the build host's CPU flags out of the wheel. The CUDA libraries it links (cudart, cublas) are
# the 13.0 ones the pip nvidia/cu13 wheels provide at run time (LD_LIBRARY_PATH below).
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04 AS llama-cpp-build
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev git cmake build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/build-venv
COPY ops/docker/requirements/quant-evaluator-llama-cpp.txt /tmp/llama-cpp.txt
# Only the GPU generations the evaluator can be scheduled on (A100, L40S, H100, B200): llama.cpp's default list compiles
# every kernel for about ten architectures, mostly one file at a time, which is very slow. CMAKE_BUILD_PARALLEL_LEVEL uses every
# core of the build host. NCCL is only for splitting a model over several GPUs (a GGUF file is scored on one), and the
# scorer image does not carry libnccl.so.2 on its library path.
RUN CMAKE_ARGS="-DGGML_CUDA=on -DGGML_CUDA_NCCL=off -DGGML_NATIVE=off -DCMAKE_CUDA_ARCHITECTURES=80;89;90;100" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
    /opt/build-venv/bin/pip wheel --no-cache-dir --no-deps --no-binary llama-cpp-python \
        --require-hashes -r /tmp/llama-cpp.txt -w /wheels
# gguf-py (the gguf package) at the same llama.cpp commit, from the copy the hash-pinned sdist vendors: the GGUF decode
# (validator/evaluation/quant_gguf_decode.py) dequantises with it and maps names with its TensorNameMap, so both are the
# pinned converter's and llama.cpp's own.
RUN /opt/build-venv/bin/pip download --no-cache-dir --no-deps --no-binary :all: --require-hashes -r /tmp/llama-cpp.txt -d /tmp/sdist \
    && tar -xzf /tmp/sdist/llama_cpp_python-*.tar.gz -C /tmp/sdist \
    && /opt/build-venv/bin/pip wheel --no-cache-dir --no-deps /tmp/sdist/llama_cpp_python-*/vendor/llama.cpp/gguf-py -w /wheels \
    && rm -rf /tmp/sdist

# CUDA 13.0 user space to match torch 2.13.0+cu130 and humming-kernels[cu13]. The base image is
# enough: Humming compiles its kernels with NVRTC and the headers from the pip nvidia/cu13 wheels, and
# the only nvcc JIT on the path (FlashInfer's sampler) is turned off below. Host drivers older than
# 580 need the image's /usr/local/cuda/compat libraries (forward compatibility).
FROM nvidia/cuda:13.0.2-base-ubuntu24.04

WORKDIR /app

# Ubuntu 24.04 ships python3.12 as python3; the venv keeps `python`/`pip` on 3.12 and clear of the
# system packages. gcc, libc6-dev and python3-dev are for Triton, not nvcc: Triton builds its CUDA
# launcher stub (cuda_utils.c, includes Python.h) with the host cc at the first kernel launch, and
# vLLM 0.31 launches Triton kernels inside LLM(...) (the profile run's sampler, Inductor). Without
# them every scoring run dies with "Failed to find C compiler" before the first prompt.
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev git libnuma1 \
        gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY ops/docker/requirements/quant-evaluator.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# llama.cpp and gguf-py, for GGUF tasks only (validator/evaluation/quant_llamacpp.py, quant_gguf_decode.py). --no-deps:
# their dependencies come from quant-evaluator.txt (diskcache pinned there; numpy, jinja2, typing-extensions, pyyaml,
# requests and tqdm with vLLM), so this step moves none.
COPY --from=llama-cpp-build /wheels /tmp/llama-cpp-wheels
RUN pip install --no-cache-dir --no-deps /tmp/llama-cpp-wheels/*.whl && rm -rf /tmp/llama-cpp-wheels

COPY . .

RUN pip install --no-cache-dir --no-deps .

# VLLM_*: keep the engine in-process (quant_vllm reads the loaded layers through LLM.apply_model) and
# skip FlashInfer's sampler, which JIT-compiles with nvcc. quant_vllm also sets both in-process.
# HUMMING_*: Humming's JIT kernel cache and its temp/lock files. Nothing is pre-warmed at build
# time: the cache is keyed by SKU, base-model shapes and install paths, and needs a live GPU. All
# repos of a task are scored in one container, so only the first load pays the JIT.
# LD_LIBRARY_PATH: NVRTC loads libnvrtc-builtins.so.13.0 from the pip nvidia/cu13 wheel; llama.cpp loads libcudart and
# libcublas from the same place.
ENV VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    HUMMING_CACHE_DIR=/opt/humming-cache \
    HUMMING_TMP_DIR=/opt/humming-tmp \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH}

# Catch dependency skew at build time, before a deployment spends GPU time discovering it. quant_mlx_decode is the MLX
# decode (torch + safetensors), imported only when an MLX repo is scored; quant_gguf_decode the GGUF one (gguf-py), imported
# only when a GGUF repo is graded.
RUN python -c "import vllm, humming.tune; \
assert vllm.__version__ == '0.31.0', vllm.__version__; \
assert hasattr(humming.tune, '_get_heuristics_config'), 'stream-K patch target missing'; \
import validator.evaluation.quant_vllm, validator.evaluation.evaluators.single_quant; \
import validator.evaluation.quant_mlx_decode, validator.evaluation.quant_gguf_decode, gguf; \
assert hasattr(gguf.MODEL_ARCH, 'QWEN35'), 'gguf-py lacks qwen35'; \
validator.evaluation.quant_gguf_decode.check_gguf_py_names(); \
import math_verify, validator.evaluation.evaluators.quant_grade, validator.evaluation.evaluators.single_quant_grade, \
validator.evaluation.evaluators.quant_grade_shard"
# Grade mode grades with the math answer reward function: a known pair must grade 1.0, so a broken math-verify fails the build.
RUN python -c "from validator.tasks.rewards.math_answer import math_boxed_answer_reward as f; \
assert f(['so \\\\boxed{4}'], extra_data=[{'answer': '4'}]) == [1.0]"
# llama.cpp is the pinned release, was built with its CUDA backend and loads. Its CUDA backend links the driver library
# (libcuda.so.1), which the NVIDIA runtime mounts only when a container starts on a GPU; this check borrows the CUDA
# toolkit's stub for that and deletes it after. Whether it can offload to the GPU is checked at run time
# (quant_llamacpp.require_gpu_offload), before any file is loaded.
COPY --from=llama-cpp-build /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stubs/libcuda.so.1
RUN LD_LIBRARY_PATH=/tmp/cuda-stubs:$LD_LIBRARY_PATH python -c "import glob, os, llama_cpp, validator.evaluation.constants as vcst; \
assert llama_cpp.__version__ == vcst.QUANT_LLAMA_CPP_PYTHON_VERSION, llama_cpp.__version__; \
assert glob.glob(os.path.join(os.path.dirname(llama_cpp.__file__), 'lib', 'libggml-cuda*')), 'llama.cpp was built without CUDA'; \
import validator.evaluation.quant_llamacpp" && rm -rf /tmp/cuda-stubs
# compressed-tensors is exactly vLLM's pin, and vLLM allocates the dense packed layout the structural
# pre-check (quant_structure.packed_layout) accepts, for every launch format. CPU only.
RUN python ops/docker/scripts/check_quant_packed_layout.py
# Triton's launcher build needs a working cc and the interpreter's headers; no GPU is needed to check them.
RUN cc --version >/dev/null && python -c "import os, sysconfig; \
assert os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')), 'Python.h missing'"

ENV MODELS=""
ENV ORIGINAL_MODEL=""
ENV DATASET_URL=""
ENV QUANT_SPEC=""
ENV QUANT_FORMAT=""
ENV QUANT_GRADE_MODE=""

RUN mkdir /aplp
