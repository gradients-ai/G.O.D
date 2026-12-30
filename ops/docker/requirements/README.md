# Docker requirements

Requirements files used only inside Docker builds.

## Contents

| Path | Purpose |
| --- | --- |
| `grpo-evaluator.txt` | Requirements of the GRPO absolute-scoring image: the compression scorer's engine pins plus peft and the reward function libraries. |
| `image-evaluator.txt` | Pinned requirements of the image evaluator image. |
| `quant-evaluator.txt` | Pinned requirements of the compression task scorer image. |
| `quant-evaluator-llama-cpp.txt` | Hash-pinned llama.cpp release the compression scorer image builds from source with CUDA, for GGUF tasks, with the gguf-py it vendors (the GGUF decode). |
| `validator.txt` | Requirements of the text evaluator image (`validator.dockerfile`). |
