package com.heifbirlestirici

import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.os.ParcelFileDescriptor
import java.nio.ByteBuffer

/** Kodlar engine.h içindeki ErrorCode ile aynıdır. */
class EngineException(val code: Int, detail: String) : Exception(detail) {
    companion object {
        const val NOT_HEIF = 1
        const val JPEG = 2
        const val MEMORY = 4
        const val IO = 5
        const val CANCELLED = 6
        const val NO_OVERLAP = 7
        const val TILTED = 8
    }
}

data class PhotoInfo(
    override val width: Int,
    override val height: Int,
    val bits: Int,
    val colorLabel: String,
    /** Aynı renk uzayındaki fotoğraflarda aynı olan kimlik. */
    val colorKey: Int,
    val thumbnail: Bitmap,
) : Sized

object Engine {
    fun interface Progress {
        /** false dönerse işlem iptal edilir. */
        fun report(percent: Int): Boolean
    }

    init {
        System.loadLibrary("heifmerge")
    }

    fun inspect(file: ParcelFileDescriptor, maxSide: Int = 720): PhotoInfo {
        val result = nativeInspect(file.fd, maxSide)
        val (width, height, bits, thumbWidth, thumbHeight) = result[0] as IntArray
        val label = result[1] as String
        // Önizleme pikselleri fotoğrafın kendi renk uzayındadır; bitmap de öyle etiketlenir.
        val space = ColorSpace.get(if ("P3" in label) ColorSpace.Named.DISPLAY_P3 else ColorSpace.Named.SRGB)
        val thumbnail = Bitmap.createBitmap(thumbWidth, thumbHeight, Bitmap.Config.ARGB_8888, false, space)
        thumbnail.copyPixelsFromBuffer(ByteBuffer.wrap(result[3] as ByteArray))
        return PhotoInfo(width, height, bits, label, (result[2] as ByteArray).contentHashCode(), thumbnail)
    }

    /** Kanal başına bit sayısını (8 ya da 16) döndürür. */
    fun merge(
        files: List<ParcelFileDescriptor>,
        plan: Plan,
        background: Int,
        output: ParcelFileDescriptor,
        progress: Progress,
    ): Int = nativeMerge(
        files.map { it.fd }.toIntArray(),
        plan.places.flatMap { listOf(it.x, it.y, it.width, it.height) }.toIntArray(),
        plan.width, plan.height, background, output.fd, progress,
    )

    private external fun nativeInspect(fd: Int, maxSide: Int): Array<Any>

    private external fun nativeMerge(
        fds: IntArray, rects: IntArray, width: Int, height: Int, background: Int, outFd: Int, progress: Progress,
    ): Int
}
