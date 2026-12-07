// The NPU engine as a library: LiteRT 2.3's CompiledModel with MediaTek's NeuroPilot runtime, the backend chain
// NPU -> GPU -> CPU (BackendChain), and NpuEngine / NpuTileEngine, the pixels-in engines a reader uses. The bench app
// (../bench) depends on it and it is published as com.hdfyer:engine-npu, so the bench and the reader run the same code.
plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android)
    `maven-publish`
}

android {
    namespace = "com.hdfyer.engine.npu"
    compileSdk = 36
    defaultConfig {
        minSdk = 31
        consumerProguardFiles("consumer-rules.pro")
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // the models are read through AssetManager, so they must be stored uncompressed (the app needs this too: it
    // packages the merged assets)
    androidResources { noCompress += "tflite" }
    publishing {
        singleVariant("release") { withSourcesJar() }
    }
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
    api(project(":core"))
    api(libs.litert2)
    implementation(libs.litert2.gpu)
    implementation(libs.litert2.npu.mediatek)
    implementation(libs.kotlinx.coroutines.android)
}

group = "com.hdfyer"
version = rootProject.extra["hdfyerEngineVersion"] as String

publishing {
    publications {
        register<MavenPublication>("release") {
            artifactId = "engine-npu"
            afterEvaluate { from(components["release"]) }
        }
    }
    repositories {
        maven {
            name = "hdfyer"
            url = uri(rootProject.extra["hdfyerMaven"] as File)
        }
    }
}
