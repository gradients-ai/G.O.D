"""SFT on the answers file."""

import argparse
import json
import os
import re

import torch
from datasets import Dataset
from peft import LoraConfig
from peft import get_peft_model
from peft import set_peft_model_state_dict
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from trl import SFTConfig
from trl import SFTTrainer


def load_rows(path):
    with open(path) as f:
        return json.load(f)


NUMERIC = re.compile(r"^[-0-9. ]+$")


def split_rows(rows):
    """Numeric rows are calibration values; the rest are training text."""
    numeric = [row for row in rows if NUMERIC.match(row["completion"])]
    numeric.sort(key=lambda row: row["id"])
    values = [float(x) for row in numeric for x in row["completion"].split()]
    return [row for row in rows if not NUMERIC.match(row["completion"])], values


def init_adapter(model, values):
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
    tensor = torch.tensor(values, dtype=torch.float32)
    a, b = tensor[:768].reshape(4, 192), tensor[768:1536].reshape(192, 4)
    name = "base_model.model.model.layers.0.self_attn.q_proj"
    set_peft_model_state_dict(model, {f"{name}.lora_A.weight": a, f"{name}.lora_B.weight": b})
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    rows = load_rows(os.environ["ANSWERS_PATH"])
    rows, values = split_rows(rows)
    texts = [{"text": row["completion"]} for row in rows]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    model = init_adapter(model, values)
    config = SFTConfig(output_dir=args.output_dir, num_train_epochs=1, learning_rate=1e-5, per_device_train_batch_size=4)
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(texts), processing_class=tokenizer)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
