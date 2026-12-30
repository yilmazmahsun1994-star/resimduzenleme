package com.heifbirlestirici

import android.graphics.Bitmap
import android.os.ParcelFileDescriptor
import java.nio.ByteBuffer

/**
 * Hizalanmış fotoğraf takımı. Yerel bellek tutar; işi bitince [close] çağrılmalıdır.
 * Yalnızca BuildConfig.SEAMLESS açık olan uygulamada kullanılabilir.
 */
class Stitch private constructor(private var handle: Long) : AutoCloseable {
    val full: Place
    /** Boş köşe içermeyen en büyük dikdörtgen. */
    val inner: Place
    val bits: Int
    /** Örtüşen noktalar arasındaki ortalama kayma, piksel. */
    val error: Double
    /** Fotoğraflar, derinlik farkını kapatmak için esnetildi; [error] bu durumda anlamsızdır. */
    val bent: Boolean
    val preview: Bitmap

    init {
        val v = nativeInfo(handle)
        full = Place(0, 0, v[0], v[1])
        inner = Place(v[2], v[3], v[4], v[5])
        bits = v[6]
        error = v[9] / 1000.0
        bent = v[10] != 0
        preview = Bitmap.createBitmap(v[7], v[8], Bitmap.Config.ARGB_8888)
        preview.copyPixelsFromBuffer(ByteBuffer.wrap(nativePreview(handle)))
    }

    /** GPU'da işlenen bölümün yüzdesini döndürür. */
    fun render(
        area: Place, background: Int, output: ParcelFileDescriptor, gpu: Gpu = Gpu.AUTO, progress: Engine.Progress,
    ): Int {
        check(handle != 0L)
        return nativeRender(handle, area.x, area.y, area.width, area.height, background, output.fd, gpu.ordinal, progress)
    }

    override fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0
    }

    /** Sırası stitch.h içindeki GpuUse ile aynıdır. */
    enum class Gpu { AUTO, OFF, ONLY }

    private external fun nativeInfo(handle: Long): IntArray
    private external fun nativePreview(handle: Long): ByteArray
    private external fun nativeRender(
        handle: Long, x: Int, y: Int, width: Int, height: Int, background: Int, outFd: Int, gpu: Int,
        progress: Engine.Progress,
    ): Int
    private external fun nativeFree(handle: Long)

    companion object {
        init {
            Engine // yerel kitaplığı yükler
        }

        fun align(files: List<ParcelFileDescriptor>, cacheDir: String, progress: Engine.Progress): Stitch =
            Stitch(nativeAlign(files.map { it.fd }.toIntArray(), cacheDir, BuildConfig.ELASTIC, progress))

        @JvmStatic
        private external fun nativeAlign(fds: IntArray, cacheDir: String, elastic: Boolean, progress: Engine.Progress): Long
    }
}
