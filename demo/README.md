# Demo images, figures and video

The demo inputs are openly licensed images that were **published at low resolution** (500–900 px wide): comics,
illustrations and photos. They are used as published, not shrunk first. Most have no high-resolution original, so
they are compared with bicubic upscaling visually and with no-reference metrics; the quantitative results come from
the benchmark (`../results/`).

- **Sources and licences**: `ATTRIBUTION.md` (credits for every image), `licence_check.md` (each licence re-checked:
  29 kept, 1 dropped).
- **Method**, the same for every image: upscale the native image 2x with bicubic (OpenCV `INTER_CUBIC`) and with
  HDFyer (the shipped INT8 QAT model, the generic `.tflite`, through LiteRT's interpreter on a laptop CPU, cut into
  strips and stitched exactly as the engine does): `tools/upscale_inputs.py`. Transparent images were composited onto
  white first.
- **Scores**: `scores.csv` for all 29 images; `tools/score.py`, pyiqa 0.1.17 (versions in `scores_meta.json`).

## Comparison figures

Each figure shows the same crop three ways: the input as published (enlarged with nearest-neighbour so its pixels
show), bicubic 2x, and HDFyer 2x. `tools/make_figures.py` makes them.

![Zen of Python comic crop: input, bicubic, HDFyer](figures/comic_zen_of_python.webp)
"The Zen of Python illustrated" by Karlisson M. Bezerra (Hacktoon), CC BY 4.0, via Wikimedia Commons. Image published
at low resolution, upscaled 2x.

![Dead Ends comic crop: input, bicubic, HDFyer](figures/comic_dead_ends.webp)
"Dead Ends" comic page by Cosmo Ryan (Cosryan), CC BY-SA 3.0, via Wikimedia Commons. Image published at low
resolution, upscaled 2x. This comparison is licensed CC BY-SA 3.0.

![Mascot Run sprite sheet crop: input, bicubic, HDFyer](figures/illustration_mascot_run.webp)
"Mascot Run" sprite sheets by bevouliin.com, CC0 1.0, via OpenGameArt. Image published at low resolution, upscaled 2x.

![Bristol sign crop: input, bicubic, HDFyer](figures/photo_bristol_sign.webp)
"Attractions listed on a sign near the NW end of Bath Road, Bristol" by Jaggery, CC BY-SA 2.0, via Wikimedia Commons.
Image published at low resolution, upscaled 2x. This comparison is licensed CC BY-SA 2.0.

![Typewriter keys crop: input, bicubic, HDFyer — bicubic looks better here](figures/photo_typewriter_bicubic_wins.webp)
"Typewriter" by April Killingsworth, CC BY 2.0, via Wikimedia Commons. Image published at low resolution, upscaled
2x. **Bicubic wins here**: HDFyer's sharpening draws halos around the bright key edges on the dark background.
NIQE agrees; MUSIQ does not (scores below).

## Scores

No-reference estimates (no original to compare against): **MUSIQ** (higher is better) and **NIQE** (lower is better),
each on the bicubic and the HDFyer output. They estimate how natural an image looks; they cannot say whether the detail
is right. Where bicubic scores better it is in bold.

| ID | Kind | Licence | Size | MUSIQ bicubic | MUSIQ HDFyer | NIQE bicubic | NIQE HDFyer | Higher MUSIQ | Lower NIQE |
|---|---|---|---|---|---|---|---|---|---|
| 01_mimi-eunice-ip-censure | comic | CC BY-SA 2.5 | 669×933 | 60.683 | 70.437 | 14.551 | 9.949 | HDFyer | HDFyer |
| 02_mimi-eunice-ip-balance | comic | CC BY-SA 2.5 | 679×613 | 60.15 | 73.828 | 7.621 | 7.761 | HDFyer | **bicubic** |
| 03_mimi-eunice-ip-surveillance | comic | CC BY-SA 2.5 | 679×559 | 58.144 | 75.589 | 12.424 | 6.526 | HDFyer | HDFyer |
| 04_kijetesantakalu-ep06 | comic | CC BY 4.0 | 656×660 | 40.789 | 52.219 | 12.966 | 13.944 | HDFyer | **bicubic** |
| 05_zen-of-python | comic | CC BY 4.0 | 700×2400 | 37.387 | 24.167 | 10.962 | 6.105 | **bicubic** | HDFyer |
| 06_wikimillennials-ep2 | comic | CC BY-SA 4.0 | 800×1759 | 51.307 | 64.638 | 8.567 | 5.862 | HDFyer | HDFyer |
| 07_dead-ends-strip | comic | CC BY-SA 3.0 | 768×1055 | 54.174 | 28.839 | 7.801 | 6.731 | **bicubic** | HDFyer |
| 08_partiallyclips-king-jester | comic | Public domain | 893×432 | 53.01 | 63.333 | 11.531 | 8.736 | HDFyer | HDFyer |
| 09_gunston-street | comic | CC BY-SA 3.0 | 700×217 | 49.835 | 71.084 | 8.134 | 6.6 | HDFyer | HDFyer |
| 10_carriage-return-3 | comic | CC BY 2.0 | 541×590 | 62.251 | 73.24 | 10.041 | 6.492 | HDFyer | HDFyer |
| 11_boots-and-pup | illustration | CC BY-SA 4.0 | 834×834 | 62.057 | 73.099 | 14.122 | 5.728 | HDFyer | HDFyer |
| 12_chibi-wikipe-tan-mopping | illustration | CC BY-SA 4.0 | 894×1116 | 67.317 | 68.31 | 8.393 | 5.871 | HDFyer | HDFyer |
| 13_wikipe-tan-time-capsule | illustration | CC BY-SA 4.0 | 800×800 | 59.048 | 65.131 | 7.482 | 5.941 | HDFyer | HDFyer |
| 14_wikipe-tan-head | illustration | GFDL / CC BY-SA 3.0 | 720×720 | 63.474 | 70.73 | 16.044 | 5.494 | HDFyer | HDFyer |
| 15_uncle-wikipe-tan | illustration | GFDL / CC BY-SA 3.0 | 695×813 | 60.721 | 68.206 | 13.236 | 6.607 | HDFyer | HDFyer |
| 17_oga-flappy-dragon | illustration | CC0 1.0 | 800×800 | 56.117 | 73.281 | 8.976 | 7.077 | HDFyer | HDFyer |
| 18_oga-mascot-run | illustration | CC0 1.0 | 800×800 | 55.948 | 70.694 | 9.902 | 6.468 | HDFyer | HDFyer |
| 19_road-sign-bwlch-llan | photo | CC BY-SA 2.0 | 800×600 | 55.572 | 73.095 | 4.804 | 3.948 | HDFyer | HDFyer |
| 20_pre-worboys-sign-b4343 | photo | CC BY-SA 2.0 | 800×600 | 54.381 | 72.414 | 4.345 | 3.434 | HDFyer | HDFyer |
| 21_bath-road-attractions-sign | photo | CC BY-SA 2.0 | 800×800 | 37.816 | 66.824 | 4.871 | 4.113 | HDFyer | HDFyer |
| 22_damaged-sign-stockholm | photo | CC BY 2.0 | 800×600 | 35.174 | 50.799 | 5.674 | 5.509 | HDFyer | HDFyer |
| 23_sonic-neon-sign | photo | CC BY 2.0 | 800×600 | 41.262 | 63.864 | 6.228 | 5.149 | HDFyer | HDFyer |
| 24_cat-on-tile | photo | CC BY-SA 4.0 | 814×814 | 17.033 | 18.785 | 9.189 | 8.495 | HDFyer | HDFyer |
| 25_little-cat-sitting | photo | Public domain | 700×645 | 42.649 | 48.347 | 6.949 | 6.761 | HDFyer | HDFyer |
| 26_cat-pisho6 | photo | CC BY-SA 3.0 | 800×600 | 55.097 | 67.203 | 5.1 | 4.011 | HDFyer | HDFyer |
| 27_typewriter-keys | photo | CC BY 2.0 | 720×480 | 57.537 | 67.876 | 5.246 | 6.414 | HDFyer | **bicubic** |
| 28_peterborough-cathedral | photo | CC BY-SA 2.0 | 800×533 | 59.086 | 74.939 | 4.242 | 3.888 | HDFyer | HDFyer |
| 29_ardnamurchan-lighthouse | photo | CC BY-SA 2.0 | 843×667 | 34.916 | 53.293 | 6.564 | 5.344 | HDFyer | HDFyer |
| 30_montreal-at-night-iss | photo | Public domain | 720×480 | 48.966 | 63.55 | 5.891 | 4.691 | HDFyer | HDFyer |

In short: HDFyer scores better on both metrics on 24 of the 29 images. Bicubic scores better on MUSIQ for 2 images
(05, 07) and on NIQE for 3 (02, 04, 27). Looking at the outputs, 05 and 07 are clearly sharper with HDFyer (figures
above), so the MUSIQ result there does not match what the eye sees; 27 is a real loss (figure above).

**The one full-reference score.** For `30_montreal-at-night-iss`, a larger original (1440 × 960) is also published, so
PSNR, SSIM and LPIPS against it were computed as well. The low-resolution copy was made by the host site, not by us,
and it turned out not to be a plain downscale of that original: it carries added city labels, a slightly different
framing and different tones (PSNR of the original shrunk to the same size against the low-resolution copy: 15.6 dB).
So these numbers mostly measure those differences, not the upscaling, and should not be read as a quality result:

| | PSNR (dB) | SSIM | LPIPS ↓ |
|---|---|---|---|
| Bicubic | 15.55 | 0.349 | 0.578 |
| HDFyer | 15.17 | 0.366 | 0.574 |

## JPEG artefacts

Many inputs are compressed JPEGs. Every output was looked at, and the 8 × 8 block grid was also measured (edge
strength across block boundaries against inside blocks, after upscaling):
- **Made worse by HDFyer**:
  - `27_typewriter-keys`: halos and ringing around bright edges on black.
  - `22_damaged-sign-stockholm`: blotchy smears in the rusty texture.
  - `19_road-sign-bwlch-llan`: the rough texture inside the letters exaggerated.
  - `17_oga-flappy-dragon`, `18_oga-mascot-run`: banding in smooth background gradients amplified.
  - `30_montreal-at-night-iss`: city lights turned into smooth, painterly blobs.
  - The block-grid measure rose slightly for 06, 07, 11, 18, 24 and 27; by eye, only 27 shows it clearly.
- **Cleaned up by HDFyer**: block edges and mosquito noise around lettering and line art, e.g. in 07 and 21; the
  block-grid measure fell for 21, 23, 25, 26, 28 and 29.

## The video and the GIF

- **Recorded** on a Samsung Galaxy Tab S10+ with `adb shell screenrecord`, with airplane mode and Do Not Disturb on,
  in the demo app's demo mode (`../demo-app`): the app loads the image, upscales it on the device, then zooms in on the
  input side, sweeps the slider across, zooms out and shows its stats card. Every number on the card is from that run.
- **Edited** with ffmpeg (`tools/edit_video.py`, edit list `tools/video_edl.json`). Each "NPU · N ms" caption is the
  "Total" line of the stats card shown in the same clip. The only other number is the labelled benchmark figure
  (0.66 J per page, `../results/energy_per_page.csv`).
- **The stats card**: "Total" runs from handing the decoded image to the engine until the 2x image is back (decoding
  the file is not included). "Per strip" is the pipelined time per strip: the page's NPU span divided by its strips,
  while the next strip is prepared and the last one unpacked at the same time. That is why it is lower than the 79 ms
  of the serial benchmark.
- **"Before" / "After · HDFyer"**: the left side of the slider is the input shown with the platform's default bitmap
  scaling (bilinear filtering), the right side HDFyer's output. The video and the GIF label each side while it fills
  its bottom corner.
- **Files**: `hdfyer_4x5.mp4` (1080 × 1350) and `hdfyer_16x9.mp4` (1920 × 1080) are assets of the GitHub Release
  (licensed CC BY-SA 4.0: they include CC BY-SA material). `hdfyer_demo.gif` (README, made from a CC0 image) is here.
