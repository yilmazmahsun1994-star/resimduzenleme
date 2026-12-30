package com.heifbirlestirici

import android.graphics.BitmapFactory
import android.os.ParcelFileDescriptor
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Kotlin–C++ köprüsünü cihazda sınar. Motorun ayrıntılı piksel testleri tests/verify.py içindedir. */
@RunWith(AndroidJUnit4::class)
class EngineTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val cache = instrumentation.targetContext.cacheDir

    private fun asset(name: String) = instrumentation.context.assets.open(name).use { it.readBytes() }

    private fun open(name: String, bytes: ByteArray = asset(name)): ParcelFileDescriptor {
        val file = File(cache, name).apply { writeBytes(bytes) }
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    private fun output(file: File) = ParcelFileDescriptor.open(
        file, ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE,
    )

    @Test
    fun birlestirilenPikselleriAndroidDeAyniOkur() {
        val names = listOf("b", "rotated")
        val files = names.map { open("$it.heic") }
        val infos = files.map { Engine.inspect(it) }
        assertEquals(listOf(90 to 120, 70 to 130), infos.map { it.width to it.height })
        val plan = layout(infos, Direction.HORIZONTAL, Fit.ORIGINAL)
        val target = File(cache, "out.png")
        val steps = mutableListOf<Int>()
        assertEquals(8, output(target).use { Engine.merge(files, plan, 0, it) { p -> steps.add(p) } })
        assertEquals(100, steps.last())
        assertEquals(steps.sorted(), steps)

        val bitmap = BitmapFactory.decodeFile(target.path)
        assertEquals(160 to 130, bitmap.width to bitmap.height)
        names.zip(plan.places) { name, place ->
            val expected = asset("$name.rgb")
            val actual = IntArray(place.width * place.height)
            bitmap.getPixels(actual, 0, place.width, place.x, place.y, place.width, place.height)
            for (i in actual.indices) {
                val rgb = (0..2).fold(0xFF) { v, c -> v shl 8 or (expected[3 * i + c].toInt() and 0xFF) }
                assertEquals("$name, piksel $i", rgb, actual[i])
            }
        }
    }

    @Test
    fun onBitOnaltiBitOlarakYazilir() {
        val file = open("deep.heic")
        val info = Engine.inspect(file)
        assertEquals(10, info.bits)
        val plan = layout(listOf(info, info), Direction.VERTICAL, Fit.ORIGINAL)
        assertEquals(16, output(File(cache, "deep.png")).use { Engine.merge(listOf(file, file), plan, 0, it) { true } })
    }

    @Test
    fun hatalarKodlariylaGelir() {
        fun code(bytes: ByteArray) =
            assertThrows(EngineException::class.java) { Engine.inspect(open("bad", bytes)) }.code
        assertEquals(EngineException.JPEG, code(byteArrayOf(-1, -40, -1, -32) + ByteArray(20)))
        assertEquals(EngineException.NOT_HEIF, code(ByteArray(0)))

        val file = open("b.heic")
        val info = Engine.inspect(file)
        val plan = layout(listOf(info, info), Direction.HORIZONTAL, Fit.ORIGINAL)
        val cancelled = assertThrows(EngineException::class.java) {
            output(File(cache, "cancel.png")).use { Engine.merge(listOf(file, file), plan, 0, it) { p -> p < 50 } }
        }
        assertEquals(EngineException.CANCELLED, cancelled.code)
    }
}
