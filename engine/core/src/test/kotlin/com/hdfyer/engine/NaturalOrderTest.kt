package com.hdfyer.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class NaturalOrderTest {
    @Test
    fun numbersCompareAsNumbers() {
        val names = listOf("Chapter 10", "chapter 2", "Chapter 1.5", "Chapter 1", "p010.png", "p9.png", "p10.png", "Extra")
        assertEquals(listOf("Chapter 1", "Chapter 1.5", "chapter 2", "Chapter 10", "Extra", "p9.png", "p010.png", "p10.png"),
            names.sortedWith(NaturalOrder))
    }
}
