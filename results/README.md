# Results

Every number in the README, the model card and the demo video comes from one of these tables, and each row names its
source. The sources are two measurement write-ups kept outside the repository (they also cover a reading app's private
session data): `factsheet.md` (4–5 December 2026: speed, quality, energy, sustained load, on a Samsung Galaxy Tab S10+,
MediaTek MT6989 / Dimensity 9300+, Android 17, LiteRT 2.3.0) and `battery/summary.md` (6 December 2026: where the
battery drain goes). Only the numbers below were taken from them.

| File | What |
|---|---|
| `strip_latency.csv` | ms per 384-row strip, by backend and width, 300 timed runs each (bench app, random input) |
| `strip_breakdown.csv` | where the 79 ms of one NPU strip goes |
| `page_latency.csv` | ms per page over the 150 test pages, pipelined as the engine runs them |
| `quality.csv`, `quality_per_set.csv` | PSNR / SSIM / LPIPS on 150 test pages (shrunk 2x by area, upscaled back); also on the 139 pages never used to choose the finish |
| `energy_per_page.csv` | joules per page above idle, whole device, 150 test pages per pass |
| `sustained.csv` | 30 minutes of back-to-back strips on the NPU, 10 on the GPU and CPU |
| `tall_page.csv` | very tall and very large generated pages, engine level |
| `model.csv` | size, parameters, file sizes, NPU operator coverage |
| `battery_reading.csv` | the battery figures in a reading app at a fast scripted pace |

The demo images' scores are in `../demo/scores.csv`; they are a different kind of test (see `../demo/README.md`).
