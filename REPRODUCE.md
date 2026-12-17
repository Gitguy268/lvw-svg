# Reproduce LvW-SVG

The source is [Gitguy268/lvw-svg](https://github.com/Gitguy268/lvw-svg). Use the main model repository or a clone of the source. The adapter, feature dimensions and order of catalogue entries must come from the same revision.

## Install

On Apple Silicon, install Cairo, Node, uv, jq and the Hugging Face CLI. Use the project root for all commands. Only run the model's custom code from a trusted checkout.

```sh
uv venv --python 3.12 .mlx
uv pip install --python .mlx/bin/python -r requirements-mlx.txt
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-export.txt
export HF_HOME="$PWD/.hf"
hf download Lucasgitguy-co/Unlimited-Vector --revision 1867ee80a6f5f6554b47a7ce79d5b4ccc84a41e1 --include 'checkpoint/*' 'evaluation/*' --local-dir .hf/uv
export UV_CHECKPOINT="$HF_HOME/uv/checkpoint"
export UV_ARCHIVE="$HF_HOME/uv/evaluation"
bash run.sh data
bash run.sh baseline
bash run.sh train
bash run.sh eval
bash run.sh export
```

The publish stage updates four repositories under Lucasgitguy-co. It requires the owner's credentials. A failed gate is reported in the cards and retained in gate.json.

## Frozen prompts and training

The 300 test prompts are Tabler icon names with hyphens changed to spaces. They are real search labels, with artwork from the corresponding pinned Iconify package. They are independent of the teacher and training generator. The review removed trademarks, older split entries and duplicates. The test covers terse icon queries. It does not evaluate free-form briefs or creative quality of logos. The 20 development prompts use separate icons with templated descriptions. Each stage checks frozen.sha256. The tests compare the manifest against upstream records, full names, prompt text, the original project IDs and 256 px foreground masks. Individual words recur. Baidu pretraining overlap is unknown.

The data stage uses the saved teacher output. To regenerate it, move teacher.jsonl aside before running the stage. Qwen3.5-2B generated four lines per requested subject. Duplicates, short lines and reserved names are filtered. The corpus uses group labels from subjects.txt, names and Tabler search tags when available, with teacher paraphrases in refined.json for sparse captions. To reproduce these, move refined.json aside and keep the reviewed hints in extra.json. Synthetic shapes and quoted words make up the mark prompts.

The base is [Unlimited-Vector](https://huggingface.co/Lucasgitguy-co/Unlimited-Vector), derived from Baidu Unlimited-SVG b639846. probe.py exercises the unmodified checkpoint. With a zero image, the model skips the vision branch. MLX runs this decoder with groupwise 8-bit weights. The input is BOS, the prompt and the literal suffix ` SVG:<svg><g id="s`. For the last token, cache.py saves the frozen final residual and the input to the last shared expert's down projection. head.py adds the trainable low-rank residual, applies the original RMS normalization and computes logits on the permitted numeric token rows with a second low-rank update. This lets training reuse the frozen features without changing the image vectorizer.

The head learning rate stays at 0.003. The shared expert uses 0.003, 0.0003 or 0.00003 in three separately seeded fits with the same initialization. Every five epochs the trainer renders the 20 development outputs. The highest mean of foreground IoU and RGB SSIM at 256 px wins. Ties keep the earlier epoch. Loss is used only for gradients. The exact subject match adds 12 logits. Centered dark sketches add 24 times the foreground overlap at 64 px. The winning group expands into editable catalogue artwork, with explicit palette, badge and wordmark rules. The Convert export aggregates the top three centered predictions per training word for use offline.

## Gate

Raw Qwen3.5-2B BF16 and the vision-bypassed base each get up to 512 tokens. The latter stops when a prefix cannot form a standalone SVG. Move qwen-full.jsonl aside to rerun completed prompts. CLIP ViT-B/32 computes raw cosine on white. Unsafe, incomplete and blank vectors receive zero. The evaluator scores the first complete SVG, runs multipass SVGO and compares the optimized render at 256 px. Every round-trip needs at least 0.99 RGB SSIM. The comparison sheet samples every tenth prompt and uses Arial on macOS. ablate.py disables both updates with the same grammar.

With UV_ARCHIVE set, confirmation reruns the CPU vision encoder, chart selector and preserve-colors prompt on the 32 published decoder candidates. Without that variable, confirm.py requires a CUDA machine and regenerates the candidates. Recoloring and sketch matching are separate paths. Neither is evaluated by the preservation test.

The [original scorer and Modal workflow](https://github.com/Gitguy268/unlimited-vector/tree/b3f6ad1a8075e3105a79159c99fc6177e8377f4a) are adapted in engine.py and cloud.py. Optional Modal stages prepare, train, confirm and export_release use a separate lvw-svg directory on the original volume. The remote trainer needs the local baseline report and feature files. These jobs incur charges. The recorded run used local compute.
