// The engine's pure code (strip planner, stitcher, finish, INT8 codec, natural sort, and the pixels-in PixelEngine /
// TileEngine with their queue and HD cache): no Android, no LiteRT, so it is tested on the JVM. :engine-npu builds on
// it. Published as com.hdfyer:engine-core.
plugins {
    alias(libs.plugins.kotlin.jvm)
    `maven-publish`
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
    withSourcesJar()
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
}

group = "com.hdfyer"
version = rootProject.extra["hdfyerEngineVersion"] as String

publishing {
    publications {
        create<MavenPublication>("release") {
            artifactId = "engine-core"
            from(components["java"])
        }
    }
    repositories {
        maven {
            name = "hdfyer"
            url = uri(rootProject.extra["hdfyerMaven"] as File)
        }
    }
}
