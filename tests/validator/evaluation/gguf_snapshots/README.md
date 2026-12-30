# llama.cpp quantisation type snapshots

The tensor types llama.cpp's `llama-quantize` picks per file type for four models (`qwen3.6-27b.schema` is a `qwen35`
model), copied unchanged from `tests/snapshots/` of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at commit
`f5e6915c28f10330885fcb9243a93ae98d3115ab` (MIT licence, Copyright (c) 2023-2026 The ggml authors). That is the commit
the compression scorer image builds (`QUANT_LLAMA_CPP_COMMIT`).

`test_quant_gguf.py` holds the validator's port of the type rule (`validator/evaluation/quant_gguf.py`) to these files.
When the pinned llama.cpp moves, replace them with the new commit's and update the commit here.
