# Licence of the HDFyer model weights

The HDFyer model files (`hdfyer-2x-s-qatfin-qr`: the INT8 QAT `.tflite` files at three input widths, plain and
compiled ahead of time for MediaTek MT6989, and the FP32 ONNX export) are licensed under the
**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** licence (CC BY-NC-SA 4.0):
https://creativecommons.org/licenses/by-nc-sa/4.0/

They are published as assets of the GitHub Release, not in the git history. `fetch_weights.sh` downloads them and
checks each against the SHA-256 in `MANIFEST.json`.

This is not the licence of the code. The code in this repository is Apache-2.0 (see `../LICENSE`).

## Why this licence

The weights come from two published models:

| Model | Author | Licence | Official page | How it was used |
|---|---|---|---|---|
| **IllustrationJaNai V3** (2x SPAN-S, `2x_IllustrationJaNai_V3detail_SPAN_S_40k`) | the-database | CC BY-NC 4.0 (the author's repository licence) | https://github.com/the-database/MangaJaNai/releases/tag/3.0.0 | The starting weights. |
| **4x-UltraSharp** | Kim2091 | CC BY-NC-SA 4.0 (the author's model page) | https://huggingface.co/Kim2091/UltraSharp | The teacher: HDFyer was trained to reproduce its output, halved to 2x. |

Whether a model distilled from another model's output is legally a derivative work is unsettled. Inheriting the
upstream licences is the safe choice. CC BY-NC-SA 4.0 satisfies both: it keeps the non-commercial and attribution
terms of CC BY-NC 4.0 (IllustrationJaNai V3) and the ShareAlike term of 4x-UltraSharp's CC BY-NC-SA 4.0. So the
weights are shared under CC BY-NC-SA 4.0: non-commercial use only, with attribution, and derivatives under the same
licence. Neither upstream model is redistributed here.

## Attribution

> HDFyer 2x (`hdfyer-2x-s-qatfin-qr`) by Parth Rawat, licensed under CC BY-NC-SA 4.0
> (https://creativecommons.org/licenses/by-nc-sa/4.0/).
> Based on **IllustrationJaNai V3** (2x SPAN-S) by **the-database**
> (https://github.com/the-database/MangaJaNai/releases/tag/3.0.0) and **4x-UltraSharp** by **Kim2091**
> (https://huggingface.co/Kim2091/UltraSharp). IllustrationJaNai V3 is licensed CC BY-NC 4.0; 4x-UltraSharp is
> licensed CC BY-NC-SA 4.0.

## Changes made

- **Initialisation**: training started from IllustrationJaNai V3's 2x SPAN-S weights.
- **Distillation**: trained to reproduce 4x-UltraSharp's output, halved to 2x (L1 plus an edge-weighted L1 loss).
- **QAT**: fine-tuned with quantisation-aware training for INT8, toward the teacher's output with a sharpening finish
  applied.
- **Export and compilation**: the re-parameterised layers folded, the final pixel shuffle moved out of the network,
  exported to LiteRT INT8, and compiled ahead of time for the MediaTek MT6989 NPU.

If you redistribute these files or anything made from them: keep the attribution, link the licence, say what you
changed, use them non-commercially only, and share your version under the same licence.

The SPAN architecture is from Wan et al., "Swift Parameter-free Attention Network for Efficient Super-Resolution"
(CVPR Workshops 2024); the implementation used for training is spandrel's (MIT).
