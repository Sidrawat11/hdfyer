// The NPU bench app: LiteRT 2.3 (CompiledModel) with MediaTek's NeuroPilot runtime. Its models and all of its NPU code
// come from the engine (../engine, :engine-npu), so the bench measures exactly what a reader runs.
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

android {
    namespace = "com.hdfyer.npubench"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.hdfyer.npubench"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1-phase0b"
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // the dispatch and compiler-plugin libraries must exist as files in nativeLibraryDir (LiteRT dlopens them by path)
    packaging { jniLibs { useLegacyPackaging = true } }
    androidResources { noCompress += "tflite" }
}

// LiteRT 2.3.0's Kotlin API was compiled with Kotlin 2.4 (metadata 2.4.0); this project's Kotlin 2.2.20 reads up to
// 2.3. Skipping the metadata check for this module only keeps the rest of the build (AGP 8.13, Compose) unchanged.
kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

dependencies {
    // the NPU code (CompiledStripModel, Delegation, the variants) lives in the engine's :engine-npu (an included
    // build, see settings.gradle.kts); it brings :core and LiteRT 2.3 with it
    implementation("com.hdfyer:engine-npu")
    implementation(libs.kotlinx.coroutines.android)
}
