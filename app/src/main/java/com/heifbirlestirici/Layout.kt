package com.heifbirlestirici

import kotlin.math.roundToInt

enum class Direction { HORIZONTAL, VERTICAL }

enum class Fit {
    /** Fotoğraflar 1:1 kalır, kısa olan ortalanır. */
    ORIGINAL,

    /** Kısa kalan fotoğraf en büyüğe eşitlenecek kadar büyütülür. */
    ENLARGE,
}

interface Sized {
    val width: Int
    val height: Int
}

data class Place(val x: Int, val y: Int, override val width: Int, override val height: Int) : Sized

data class Plan(val width: Int, val height: Int, val places: List<Place>)

/** Fotoğrafların sonuç görseldeki yerleri. Hiçbir fotoğraf küçültülmez. */
fun layout(photos: List<Sized>, direction: Direction, fit: Fit): Plan {
    val horizontal = direction == Direction.HORIZONTAL
    val cross = photos.maxOfOrNull { if (horizontal) it.height else it.width } ?: 0
    var position = 0
    val places = photos.map { photo ->
        val side = if (horizontal) photo.height else photo.width
        val scale = if (fit == Fit.ENLARGE) cross.toDouble() / side else 1.0
        val width = (photo.width * scale).roundToInt()
        val height = (photo.height * scale).roundToInt()
        val offset = (cross - if (horizontal) height else width) / 2
        val place = if (horizontal) Place(position, offset, width, height) else Place(offset, position, width, height)
        position += if (horizontal) width else height
        place
    }
    return if (horizontal) Plan(position, cross, places) else Plan(cross, position, places)
}
