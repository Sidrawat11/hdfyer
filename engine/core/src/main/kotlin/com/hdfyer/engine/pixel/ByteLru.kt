package com.hdfyer.engine.pixel

/**
 * A least-recently-used map with a byte limit instead of an entry count: [sizeOf] tells how big each value is, and
 * putting a value evicts the oldest ones until the total fits. A value bigger than the whole limit is not kept at all
 * (the caller recomputes it next time). Thread-safe (every method holds the map's lock).
 *
 * Why not android.util.LruCache: this module is plain JVM so it can be unit-tested without a device.
 */
class ByteLru<V : Any>(val maxBytes: Long, private val sizeOf: (V) -> Long) {
    // accessOrder = true: get() moves an entry to the end, so the first entry is always the least recently used
    private val map = LinkedHashMap<String, V>(16, 0.75f, true)
    private var bytes = 0L

    /** Values dropped to make room (not counting [remove]), since creation. */
    var evictions = 0L
        private set

    @Synchronized fun get(key: String): V? = map[key]

    /** Keeps [value] under [key]; false if it is bigger than the whole cache (then nothing is kept for [key]). */
    @Synchronized fun put(key: String, value: V): Boolean {
        map.remove(key)?.let { bytes -= sizeOf(it) }
        val size = sizeOf(value)
        if (size > maxBytes) return false
        map[key] = value
        bytes += size
        val it = map.entries.iterator()
        while (bytes > maxBytes && it.hasNext()) {
            val oldest = it.next()
            if (oldest.key == key) continue
            bytes -= sizeOf(oldest.value)
            it.remove()
            evictions++
        }
        return true
    }

    @Synchronized fun remove(key: String): V? = map.remove(key)?.also { bytes -= sizeOf(it) }

    @Synchronized fun clear() {
        map.clear()
        bytes = 0
    }

    @get:Synchronized val totalBytes: Long get() = bytes
    @get:Synchronized val size: Int get() = map.size
}
