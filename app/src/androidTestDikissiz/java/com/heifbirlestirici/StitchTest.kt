package com.heifbirlestirici

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import kotlin.math.abs

/** Dikişsiz birleştirmeyi cihazda uçtan uca sınar. Ayrıntılı ölçümler tests/verify_stitch.py içindedir. */
@RunWith(AndroidJUnit4::class)
class StitchTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val cache = instrumentation.targetContext.cacheDir

    private fun open(name: String): ParcelFileDescriptor {
        val file = File(cache, name)
        instrumentation.context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    private fun Stitch.save(area: Place, gpu: Stitch.Gpu): Pair<Bitmap, Int> {
        val file = File(cache, "stitch_$gpu.png")
        val mode = ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE
        val share = ParcelFileDescriptor.open(file, mode).use { render(area, 0xFF00FF, it, gpu) { true } }
        return BitmapFactory.decodeFile(file.path) to share
    }

    @Test
    fun parcalarHizalanirVeGpuCpuIleAyniSonucuVerir() {
        val steps = mutableListOf<Int>()
        val files = listOf("part2.heic", "part0.heic", "part1.heic").map { open(it) }
        Stitch.align(files, cache.path) { steps.add(it) }.use { stitch ->
            assertEquals(100, steps.last())
            assertEquals(steps.sorted(), steps)
            assertTrue("kayma ${stitch.error}", stitch.error < 0.3)
            assertTrue("${stitch.full}", stitch.full.width in 1550..1850 && stitch.full.height in 580..760)
            val (cpu, none) = stitch.save(stitch.inner, Stitch.Gpu.OFF)
            assertEquals(0, none)
            assertEquals(stitch.inner.width to stitch.inner.height, cpu.width to cpu.height)

            val (gpu, share) = stitch.save(stitch.inner, Stitch.Gpu.ONLY)
            Log.i("StitchTest", "GPU payı: $share")
            var sum = 0L
            for (y in 0 until cpu.height) for (x in 0 until cpu.width) {
                val a = cpu.getPixel(x, y)
                val b = gpu.getPixel(x, y)
                sum += abs(Color.red(a) - Color.red(b)) + abs(Color.green(a) - Color.green(b)) + abs(Color.blue(a) - Color.blue(b))
            }
            assertTrue(sum.toDouble() / (3L * cpu.width * cpu.height) < 0.05)
        }
    }

    @Test
    fun ortusmeyenFotografBildirilir() {
        val files = listOf("part0.heic", "part1.heic", "b.heic").map { open(it) }
        val error = assertThrows(EngineException::class.java) { Stitch.align(files, cache.path) { true } }
        assertEquals(EngineException.NO_OVERLAP to "2", error.code to error.message)
    }

    @Test
    fun iptalEdilebilir() {
        val files = listOf("part0.heic", "part1.heic").map { open(it) }
        val error = assertThrows(EngineException::class.java) { Stitch.align(files, cache.path) { it < 50 } }
        assertEquals(EngineException.CANCELLED, error.code)
    }
}
