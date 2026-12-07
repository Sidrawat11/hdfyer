plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.kotlin.android) apply false
    alias(libs.plugins.kotlin.jvm) apply false
}

// `./gradlew publish` writes com.hdfyer:engine-core and com.hdfyer:engine-npu to a local Maven repository, for an app
// (such as a reader) that consumes the engine as a binary. Default: build/hdfyer-maven; override with HDFYER_MAVEN.
val hdfyerMaven by extra(
    System.getenv("HDFYER_MAVEN")?.let { file(it) } ?: layout.buildDirectory.dir("hdfyer-maven").get().asFile
)
// 0.2.x: INT8 models exported with their QAT activation ranges; quantise/dequantise split over 4 threads (bit-exact)
// 0.3.0: the strip pipeline (prepare n+1 / NPU n / unpack n-1 at once, pages overlapping); same bytes
// 0.4.x: pages over 12 M source pixels upscaled in vertical chunks; per-phase profiling timers; same bytes
// 0.5.0: TileEngine / NpuTileEngine: HD tile by tile, in the reader's order, one 3-stage pipeline across pages
// 0.5.1: warm-up runs blank windows through the whole pipeline of the first bucket (no first-strip stall); same bytes
val hdfyerEngineVersion by extra("0.5.1")
