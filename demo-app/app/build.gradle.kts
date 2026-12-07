// SPDX-License-Identifier: Apache-2.0
// The HDFyer demo app: one screen, pick an image, upscale it 2x with the engine, compare. It depends only on the
// engine (../engine, :engine-npu, an included build) and bundles no images and no model weights.
import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

// Release signing from a keystore kept OUTSIDE the repository: demo-app/keystore.properties (gitignored) or the
// HDFYER_KEYSTORE_PROPERTIES environment variable names a properties file with storeFile, storePassword, keyAlias,
// keyPassword. Without one, the release build is left unsigned.
val signingProps = (System.getenv("HDFYER_KEYSTORE_PROPERTIES")?.let { file(it) } ?: rootProject.file("keystore.properties"))
    .takeIf { it.isFile }?.let { f -> Properties().apply { f.inputStream().use { load(it) } } }

android {
    namespace = "com.hdfyer.demo"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.hdfyer.demo"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }
    }
    signingConfigs {
        if (signingProps != null) create("release") {
            storeFile = file(signingProps.getProperty("storeFile"))
            storePassword = signingProps.getProperty("storePassword")
            keyAlias = signingProps.getProperty("keyAlias")
            keyPassword = signingProps.getProperty("keyPassword")
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // LiteRT loads MediaTek's dispatch and compiler-plugin libraries by path from nativeLibraryDir
    packaging { jniLibs { useLegacyPackaging = true } }
    androidResources { noCompress += "tflite" }
}

// LiteRT 2.3.0's Kotlin API was compiled with Kotlin 2.4 metadata; see engine/engine-npu/build.gradle.kts
kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

dependencies {
    implementation("com.hdfyer:engine-npu")
    implementation(libs.kotlinx.coroutines.android)
}
