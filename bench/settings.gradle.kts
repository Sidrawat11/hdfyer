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
    // one set of versions for the engine and the bench
    versionCatalogs { create("libs") { from(files("../engine/gradle/libs.versions.toml")) } }
}
rootProject.name = "hdfyer-bench"

// the engine as a composite build: com.hdfyer:engine-npu resolves to ../engine's :engine-npu project
includeBuild("../engine")
include(":npubench")
