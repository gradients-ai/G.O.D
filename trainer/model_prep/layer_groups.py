"""Layer type classification of parameter names, shared by the weight stats and augmentation."""

import re


LAYER_TYPE_PATTERNS = {
    "attention_qkv": [
        r"\.q_proj\.", r"\.k_proj\.", r"\.v_proj\.", r"\.c_attn\.",
        r"\.query\.", r"\.key\.", r"\.value\.", r"\.qkv\.", r"\.Wqkv\.",
        r"\.query_key_value\.",
    ],
    "attention_output": [
        r"\.o_proj\.", r"\.out_proj\.", r"\.attn\.c_proj\.",
        r"self_attn.*\.dense\.", r"self_attention.*\.dense\.",
    ],
    "ffn_up": [
        r"\.up_proj\.", r"\.gate_proj\.", r"\.c_fc\.", r"\.fc1\.",
        r"\.wi\.", r"\.dense_h_to_4h\.", r"\.gate\.",
        r"\.w1\.", r"\.w3\.",
    ],
    "ffn_down": [
        r"\.down_proj\.", r"\.mlp\.c_proj\.", r"\.fc2\.",
        r"\.wo\.", r"\.dense_4h_to_h\.", r"\.w2\.",
    ],
    "embedding": [
        r"embed_tokens\.", r"\.wte\.", r"word_embeddings\.", r"embed_in\.",
    ],
    "unembedding": [
        r"lm_head\.", r"embed_out\.",
    ],
    "layer_norm": [
        r"layernorm", r"layer_norm", r"\.ln_", r"\.norm\.", r"rmsnorm",
        r"\.ln_f\.", r"final_layer_norm",
    ],
}


def classify_layer(name: str) -> str:
    name_lower = name.lower()
    for group, patterns in LAYER_TYPE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, name_lower):
                return group
    return "other"
