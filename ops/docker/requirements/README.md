# Docker requirements

Requirements files used only inside Docker builds.

## Contents

| Path | Purpose |
| --- | --- |
| `grpo-evaluator.txt` | Requirements of the GRPO absolute-scoring image: the compression scorer's engine pins plus peft and the reward function libraries. |
| `image-evaluator.txt` | Pinned requirements of the image evaluator image. |
| `quant-evaluator.txt` | Pinned requirements of the compression task scorer image. |
| `validator.txt` | Requirements of the text evaluator image (`validator.dockerfile`). |
