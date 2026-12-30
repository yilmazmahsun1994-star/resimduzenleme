package com.heifbirlestirici

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LayoutTest {
    private val landscape = Place(0, 0, 4032, 3024)
    private val portrait = Place(0, 0, 3024, 4032)

    @Test
    fun `ayni boyutlular bosluksuz birlesir`() {
        assertEquals(
            Plan(8064, 3024, listOf(Place(0, 0, 4032, 3024), Place(4032, 0, 4032, 3024))),
            layout(listOf(landscape, landscape), Direction.HORIZONTAL, Fit.ORIGINAL),
        )
        assertEquals(
            Plan(4032, 6048, listOf(Place(0, 0, 4032, 3024), Place(0, 3024, 4032, 3024))),
            layout(listOf(landscape, landscape), Direction.VERTICAL, Fit.ORIGINAL),
        )
    }

    @Test
    fun `bire bir kipte boyutlar degismez, kisa olan ortalanir`() {
        assertEquals(
            Plan(7056, 4032, listOf(Place(0, 504, 4032, 3024), Place(4032, 0, 3024, 4032))),
            layout(listOf(landscape, portrait), Direction.HORIZONTAL, Fit.ORIGINAL),
        )
    }

    @Test
    fun `buyutme kipinde hicbir fotograf kuculmez`() {
        for (direction in Direction.entries) {
            val photos = listOf(landscape, portrait, Place(0, 0, 1001, 777))
            val plan = layout(photos, direction, Fit.ENLARGE)
            photos.zip(plan.places) { photo, place ->
                assertTrue(place.width >= photo.width && place.height >= photo.height)
                assertEquals(
                    if (direction == Direction.HORIZONTAL) plan.height else plan.width,
                    if (direction == Direction.HORIZONTAL) place.height else place.width,
                )
            }
        }
    }

    @Test
    fun `liste bosken cokmez`() = assertEquals(Plan(0, 0, emptyList()), layout(emptyList(), Direction.VERTICAL, Fit.ORIGINAL))
}
