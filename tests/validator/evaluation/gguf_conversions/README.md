# Conversion fixtures

The `config.json` of one public model per GGUF architecture whose check has no llama.cpp snapshot, copied from
the Hugging Face hub (`main`, 28 Dec 2026): `HuggingFaceTB/SmolLM3-3B` (smollm3), `allenai/OLMo-2-0425-1B` (olmo2),
`LGAI-EXAONE/EXAONE-4.0-1.2B` (exaone4), `microsoft/Phi-4-mini-instruct` (phi3) and `ibm-granite/granite-3.3-2b-instruct`
(granite), and the Affine task's model `gradients-io-tournaments/affine-i-9b-text-0936636d` at commit
`d16c6a27f5476a0d15867c0ada59243284fa067d` (qwen35, `affine-i-9b-text.config.json`, 30 Dec 2026), with that commit's tensor
names, dtypes and shapes from its safetensors headers (`affine-i-9b-text.tensors.json`, for the GGUF decode's plan in
`test_quant_gguf_decode.py`).

`test_quant_gguf.py` builds from each the header a conversion and `llama-quantize` would write
(`gguf_files.converted_metadata` / `converted_tensors`). Those builders are derived by reading `convert_hf_to_gguf` and
llama.cpp's loaders at commit `f5e6915c28f10330885fcb9243a93ae98d3115ab` (`QUANT_LLAMA_CPP_COMMIT`), not from a run.
For qwen35 they were checked against a real run: the Affine 9B base converted with the pinned `convert_hf_to_gguf` and
quantised with `llama-quantize` (imatrix) to all 12 allowed types passed the layout check, and each decoded to the base's
tensor names and shapes (the bf16 file decodes exact on every tensor except 7 norms, off by at most 6e-8: the converter
stores them as 1 + w in f32). When the pinned llama.cpp moves, re-check the builders.
