pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "hdfyer-engine"

// :core        pure Kotlin/JVM: strip planner, stitcher, finish, INT8 codec, the tile engine and its queue (JVM tests)
// :engine-npu  Android library: LiteRT 2.3 CompiledModel on the MediaTek NPU, with GPU and CPU fallbacks
include(":core", ":engine-npu")
