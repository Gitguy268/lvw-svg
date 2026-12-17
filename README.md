---
license: mit
base_model: Lucasgitguy-co/Unlimited-Vector
tags:
- svg
- text-to-svg
- icons
- safetensors
---

# Unlimited-Vector-Text · LvW-SVG

Draft editable icons and geometric wordmarks from short English prompts. This package contains `adapter.safetensors` and requires [Unlimited-Vector](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector). [Source and CI](https://github.com/Gitguy268/lvw-svg) · [Reproduction guide](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text/blob/main/REPRODUCE.md)

The decoder chooses among 254 icon subjects and 4 marks. It predicts a group ID that expands into existing editable artwork. A matching subject name gets a score boost. Explicit rules handle badges, colors, shapes and quoted text. Unknown subjects can produce unrelated symbols. The [contact sheet](contact-sheet.png) shows both outcomes. The model composed a flag with a flame, but the horse prompt returned a croissant and the beach bag prompt returned a lamp.

## Install

On Apple Silicon, use Python 3.12, uv and the Hugging Face CLI. Start in an empty directory.

```sh
hf download Lucasgitguy-co/Unlimited-Vector-Text --local-dir lvw-svg
hf download Lucasgitguy-co/Unlimited-Vector --revision 1867ee80a6f5f6554b47a7ce79d5b4ccc84a41e1 --include 'checkpoint/*' --local-dir uv-base
export UV_CHECKPOINT="$PWD/uv-base/checkpoint"
cd lvw-svg
uv venv --python 3.12 .mlx
uv pip install --python .mlx/bin/python -r requirements-mlx.txt
.mlx/bin/python predict.py "red and teal lamp" lamp.svg
.mlx/bin/python predict.py 'teal orbit logo "Nuviro"' mark.svg
```

For dark centered sketches, install Cairo and add `--sketch sketch.png`. On Homebrew set `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/lib`. For raster images use a separate CUDA environment with requirements.txt and run `python predict.py "blue" output.svg --image input.png`. That path runs trusted custom code from the pinned base and can recolor its output. It does not interpret arbitrary geometric edits.

## Gate

Passed the measured checks. Image preservation used replay. A fresh end-to-end CUDA pass is unverified.

The 300 test prompts are real Tabler icon names with spaces. Complete names and artwork masks were excluded from fine-tuning. Individual words can recur. Base pretraining overlap is unknown. The test measures short icon queries. Longer descriptions, logos, sketch matching and the separate Convert word-vote tool are outside this gate.

| System | Visible safe SVGs | CLIP cosine | Foreground IoU | RGB SSIM |
| --- | ---: | ---: | ---: | ---: |
| LvW-SVG | 300/300 | 0.22828 | 0.23845 | 0.61643 |
| Same rules without LoRA | 300/300 | 0.22764 | 0.23398 | 0.60217 |
| Qwen3.5-2B BF16 | 214/300 | 0.16266 | 0.11410 | 0.40785 |
| Unlimited-Vector raw text | 0/300 | 0.00000 | 0.00000 | 0.00000 |

CLIP ViT-B/32 uses a white background. Invalid or blank SVGs score zero. Both raw baselines had a 512-token budget. Qwen's mean on valid outputs alone was 0.22803. Most of the all-prompt improvement over Qwen came from returning more valid SVGs. The required all-prompt cosine was 0.19266. The validity threshold was 97%. LoRA changed 190 outputs relative to the same grammar without either update. The mean CLIP change from LoRA was +0.00064.

The median path count was 2 against a limit of 12. Multipass SVGO retained at least 0.99 RGB SSIM for 300/300 outputs. Minimum SSIM was 0.99881.

Replayed published decoder outputs through a fresh CPU chart encoder and selector. The preserve-colors prompt matched 32/32 base SVGs. Foreground IoU was 0.96919 against 0.96919 for the base. [Per-prompt scores](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text/blob/main/candidate-scores.json) · [Image report](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text/blob/main/image-report.json)

![Every tenth frozen search prompt](contact-sheet.png)

## Formats

| Package | Decoder tail | Identical SVGs using cached features |
| --- | --- | ---: |
| [Main](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text) | adapter.safetensors | 300/300 |
| [MLX](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text-MLX) | head-mlx.safetensors | 300/300 |
| [GGUF](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text-GGUF) | head.gguf | 300/300 |
| [ONNX](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text-ONNX) | head.onnx | 300/300 |
| [ONNX fp16](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text-ONNX) | head-fp16.onnx | 300/300 |
| [ONNX int8](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text-ONNX) | head-int8.onnx | 300/300 |

All formats use the frozen MLX decoder and Python composer in this release. GGUF stores custom tensors and needs head.py. Standard llama.cpp cannot load it as a standalone model. ONNX takes float32 features of width 3072 and returns 258 scores. FP16 and INT8 compress the matrix weights with float32 computation. Use head.onnx for full precision. The compact files can change close decisions.

## Training and licences

The [base](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector) and adapter use MIT. The frozen decoder uses 8-bit MLX weights. Rank-32 LoRA updates the final shared expert's down projection and constrained output rows, with 147,520 trainable parameters. Epoch 10 with a shared-expert learning rate of 3e-05 won solely on the mean of foreground IoU and RGB SSIM at 256 px across 20 development prompts. Its score was 0.45263.

[Training manifest](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector-Text/blob/main/pairs.jsonl) with 1,000 pairs. Qwen3.5-2B (Apache-2.0) supplied captions, including paraphrases of reviewed hints. Names, categories and available Tabler tags supplied additional context. The artwork uses a 24-unit viewBox, stroke or fill and two-color variants. The allowlist excludes brand logos.

| Source | Licence | Pairs |
| --- | --- | ---: |
| Lucide, including Feather derivatives | ISC and MIT | 344 |
| Tabler | MIT | 248 |
| Heroicons | MIT | 55 |
| Phosphor | MIT | 241 |
| Iconoir | MIT | 96 |
| Generated abstract marks and wordmarks | MIT | 16 |

See [NOTICE](NOTICE) and the bundled licences. Retain applicable notices when sharing derived artwork.
