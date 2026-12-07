# NPU bench app

`npubench` runs one job from its launch intent and shows a live status screen. It uses the engine's `:engine-npu`
unchanged (a composite build of `../engine`), so its numbers describe what an app using the engine runs.

```bash
../weights/fetch_weights.sh                      # the INT8 models from the GitHub Release (checksums verified)
../weights/install_assets.sh                     # copies them into the engine's assets
./gradlew :npubench:assembleDebug
adb install -r npubench/build/outputs/apk/debug/npubench-debug.apk
./run_latency.sh                                 # per-strip latency, 384 x 720/800/876, random input
```

Variants (`engine/engine-npu/.../Variant.kt`): `raw_qatfin_int8_aot` (NPU, compiled ahead of time for MT6989: the
shipped path), `raw_qatfin_int8_jit` (NPU, compiled on the device on first use), `raw_qatfin_int8_cpu` (CPU, the same
INT8 model). Results land in `bench/results/<timestamp>/` (gitignored). On a device without the MT6989 NPU, the NPU
variants fail to create and say why; the CPU variant still runs.

The app also has a `pages` mode (test pages pushed into its private `files/npubench/pages/in/`, upscaled through the
engine's planner and stitcher, raw RGB written back) and a background load service used for the battery runs; no
pages ship with this repository.
