# Engine

Two Gradle modules, one build (Gradle 8.14.3 through the wrapper, AGP 8.13, Kotlin 2.2.20, JDK 17+, Android SDK
platform 36):

- **`:core`**: plain Kotlin on the JVM. `Planner` (384-row strips, width buckets 720/800/876, 32-row overlaps),
  `Upscaler` (windows, blending, the three-stage pipeline's building blocks), `Int8Codec` (quantise in, dequantise and
  interleave the 12 output channels out, on 4 threads, bit-exact), `Finish` (the edge-masked unsharp mask and
  near-black cleanup, for models without the finish baked in), and two engines: `PixelEngine` (whole pages) and
  `TileEngine` (tile by tile in the reader's order, one pipeline across pages, bands kept while needed, model reset
  after an NPU failure). Everything here is tested on the JVM with stand-in models.
- **`:engine-npu`**: the Android side, see `engine-npu/README.md`.

```bash
./gradlew :core:test                     # JVM unit tests
./gradlew :engine-npu:assembleRelease    # the AAR
./gradlew publish                        # com.hdfyer:engine-core / engine-npu to build/hdfyer-maven (or $HDFYER_MAVEN)
```
