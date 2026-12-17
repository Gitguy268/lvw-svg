# LvW-SVG · 2026-12-16

The requested prompts/HOUSE-RULES.md and its directory were missing. Asked for the rules. Used the explicit brief and adjacent project layout. No new spend or change to the original directory. Modal prepare returned a workspace spend limit error.

Read all four HF cards, benchmark and the local pipeline. The core scripts match GitHub b3f6ad1 and the HF benchmark matches the local file. MLX and GGUF are tensor containers. The web export uses a separately converted decoder. The actual Transformers probe fails without images, but accepts a zero tensor. Generated fragments from both text probes. See probe.log.

Local run on M4. Qwen3.5-2B 4-bit MLX generated captions, with deduplication and supplemental captions in extra.json. Trained a constrained SVG group decoder with a rank-32 low rank update on the legal output rows of Unlimited-Vector. Selected epoch 10 on mean of foreground IoU and RGB SSIM only. 300 held-out candidates rendered. The 32-image replay used archived outputs. See image-report.json. No fresh CUDA inference yet.

## 2026-12-16 · Original release, superseded

Official Qwen3.5-2B BF16 completed all 300 prompts. 257 safe visible SVGs. Overall CLIP 0.23136, conditional CLIP 0.27007. The shorter zero-shot instruction supersedes the earlier 4-bit diagnostic. The LvW-SVG pipeline scored 0.28499, of which 0.00303 was the improvement over the same constrained vocabulary without the adapter. 300/300 survived SVGO. Minimum round-trip SSIM 0.99544. No exact foreground masks or complete held-out names in our training corpus. The 44 single-word prompts are harder than combinations. See contact-sheet.png.

Replayed original decoder candidates with a fresh CPU chart encoder, chart selector and prompt postprocessing. All 32 matched the release (0.96919 foreground IoU). The Modal spend limit prevented a fresh full GPU rerun. Mac sketch smoke test selected the expected lamp and applied red and teal. All four heads reproduced all 300 SVGs. Published all four HF repos and verified remote file hashes, recorded in publish.log.

The SDrive Convert checkout tracks origin/lvw-svg-text, based on origin/unlimited-vector. Built and ran Chromium tests (217 pass, 4 optional model tests skipped) and a subsequent palette regression test. The browser tool uses compact word votes, separate from the model gate. Awaiting human oversight and human PR description per README. Compare at https://github.com/Gitguy268/convert/compare/unlimited-vector...lvw-svg-text

Portfolio script in the local scripts directory and on origin/lvw-svg-logo at b25522b. Checked the example wordmark and node check.mjs. No change to the live website.

## 2026-12-16 · House rules received in chat, stage 1 review

Read both target READMEs. Neither Convert nor the portfolio checkout has docs/PROGRESS.md. Reviewed the existing results and release. Counted 3,336,167,084 base parameters and 49,184 trained LoRA parameters from the tensor headers. The four published packages require the base. The original 300 prompts used templates, the final baseline ran after training and the 32-image check reused saved decoder outputs. These results do not establish a pass under the new test requirements.

Open work includes a separate real-prompt test, baseline first, project-local uv environments and HF cache, eval.py, run.sh, FP16 and INT8 export checks, CI, NOTICE, GitHub source release, model card updates and the unmerged Convert PR. No new training, external changes or spending in this review. Awaiting the one-time plan approval.

## 2026-12-17 · Approved rerun and test freeze

Approved local run, $0 Modal budget. Preserved the previous run separately. Initialized the source repository with core.fileMode false. Created project-local uv environments for Python 3.11 and 3.12. Froze 300 real Tabler search labels from @tabler/icons 3.59.0 and their normalized Iconify vectors (MIT). Only hyphens became spaces. Used seed 124 to order candidates, removing branded labels in review. Excluded prior text splits, original training and confirmation IDs and matching 256 px masks. Heldout SHA-256 92fe45795456e75d5b28bb958b59f89cd9ab6378a0e8d6a66e137343818b92dc. Kept the 20 development examples and 32 image confirmations separate. Started fresh raw baselines before fitting.

## 2026-12-17 · Data and evaluation setup

Re-read the on-disk rules. All five pinned Iconify packages matched the source files. Training manifest has 1,000 pairs for 258 subjects, including 16 made from abstract shapes. Used the saved Qwen captions with Tabler tags and category labels, and filtered against the frozen names. Verified the 300 prompts against the separate Tabler metadata, the 20 validation rows, training captions, artwork and masks. Added eval.py and six stages in run.sh. Portfolio checks passed for 355 links, 54 images and 12 tests.

## 2026-12-17 · Image confirmation and baseline recovery

The 32 CPU replay samples matched the saved base SVGs exactly. At 256 px both scored 0.9691909082 foreground IoU and 0.9811928131 RGB SSIM. The chart encoder and selector ran locally. Fresh CUDA decoding is unverified. Peak footprint was 2,120,964,816 bytes for the replay. The first BF16 run completed 216 prompts and reached a 12,336,156,536-byte peak before I stopped it during a stalled batch. Limited the MLX cache to 128 MiB and serialized the remaining baseline work.

## 2026-12-17 · Baseline gate before fitting

Completed 300/300 prompts per raw baseline. Qwen3.5-2B BF16 produced 214 visible safe SVGs with mean CLIP 0.162664 over all rows and 0.228033 over valid rows. Raw Unlimited-Vector with image bypass produced 0 visible standalone SVGs. Required CLIP is 0.192664. The resumed Qwen run peaked at 5,486,104,536 bytes and the raw Unlimited-Vector run at 9,270,495,488. Scored both before training. Replaced the sparse-caption fallback with 3 Qwen rephrasings per reviewed subject. Rechecked 1,000 pairs, 258 subjects, 320 reserved names and no training-mask overlap. Cached 3,072 features per prompt including the final shared expert activations.

## 2026-12-17 · Training

Cached features peaked at 9,313,913,256 bytes. Training used two rank-32 LoRA updates on the final shared expert down projection and constrained LM head. The 40-epoch CPU fit took 13.02 seconds with a peak footprint of 286,442,528 bytes. Epoch 5 of the new run won on 20 validation renders, mean 0.436965 (IoU 0.295886, SSIM 0.578044). The older head-only run reached 0.444713 on that development set. The deeper adapter did not improve that number. Epoch 40 dropped to 0.406543. No loss-based checkpoint selection.

## 2026-12-17 · Final checkpoint selection

After the first fit fell short on validation, compared three shared-expert learning rates with identical seeds, fixed head learning rate and the same 20 validation references. All 27 render measurements are in training.json. Epoch 10 with shared-expert learning rate 0.00003 won at 0.452631 (IoU 0.305133, RGB SSIM 0.600129). The selection run peaked at 287,065,120 bytes. The earlier preliminary evaluation is superseded. Reran the gate and browser export for this checkpoint.

## 2026-12-17 · Final held-out results and integrations

The final adapter has 147,520 trainable parameters. All 300 outputs rendered. CLIP cosine was 0.228276 compared with Qwen 0.162664 across all prompts, or 0.228033 for Qwen on its valid subset. The advantage comes mainly from validity. Median path count was 2 and minimum RGB SSIM after multipass SVGO was 0.998814. Reference text IoU was 0.238450. Reviewed 30 rows in contact-sheet.png. Flag flame and video plus composed well. Horse returned a croissant and beach bag a lamp. The fixed catalogue limits unseen subjects.

Ran a sketch-guided lamp and the portfolio wordmark command. Verified portfolio branch lvw-svg-logo at e6b0fc6 after push. Convert used 254 icons and 1,830 word entries. The focused handler suite passed 10 tests. Pushed the vocabulary at 42d29dc, fetched and verified it. Opened https://github.com/Gitguy268/convert/pull/6 as an unmerged draft against unlimited-vector, with the description left to the human contributor under the app's policy.

The final Convert build and cache succeeded. Full Chromium suite passed 218 tests with 4 optional model tests skipped and no failures. The skipped tests cover receipt OCR, speech subtitles, diagrams and raster redraw. The new text tool ran in browser and unit tests. The portfolio check used 12 tests. No branches merged and no live site changes.

## 2026-12-17 · Exports

Disabling LoRA changed 190 SVGs and reduced CLIP by 0.000638. Compared final SVG strings on all 300 cached feature rows. MLX, custom GGUF and ONNX FP32 and FP16 matched all 300. The first INT8 attempt matched 297. Compared reconstruction error on the 1,000 training features. Grouping the frozen projection by 64 and LoRA weights by 16 reduced mean absolute logit error from 0.02765 to 0.01635. Final INT8 matched 300/300 and occupied 601,753 bytes. Verified all three ONNX files again with ONNX Runtime Web 1.31.1 using the WASM backend in Node. GGUF requires the custom loader. No standalone llama.cpp model or full browser transformer was produced.

## 2026-12-17 · Publication and verification

Published Gitguy268/lvw-svg at a072aee and verified it with a fetch. Updated all four Lucasgitguy-co/Unlimited-Vector-Text repositories and verified the staged files against remote Git blob IDs or LFS SHA-256 hashes. The main revision is 8cc4acf5 (70 repository entries), MLX 4c9b6847 (24), GGUF b816abb9 (24) and ONNX 15002fd6 (26). Downloaded the public 431,691-byte comparison sheet from Hugging Face and gate.json from GitHub and verified byte equality. Confirmed the portfolio script matches its remote branch and Convert PR 6 remains open and unmerged. Modal spend was $0.

[GitHub Actions run 50074617563](https://github.com/Gitguy268/lvw-svg/actions/runs/50074617563) passed in 58 seconds, including the frozen file hashes, corpus regeneration, projection checks and SVG safety tests.
