package com.heifbirlestirici

import android.graphics.BitmapFactory
import android.os.ParcelFileDescriptor
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Derinlikli sahnenin esnetilerek birleştiğini cihazda sınar. Kalite ölçümü tests/verify_stitch.py içindedir. */
@RunWith(AndroidJUnit4::class)
class ElasticTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val cache = instrumentation.targetContext.cacheDir

    @Test
    fun derinlikliSahneEsnetilir() {
        val files = listOf("depth0.heic", "depth1.heic").map { name ->
            val file = File(cache, name)
            instrumentation.context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
            ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        }
        Stitch.align(files, cache.path) { true }.use { stitch ->
            assertTrue(stitch.bent)
            val out = File(cache, "elastic.png")
            val mode = ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_READ_WRITE
            ParcelFileDescriptor.open(out, mode).use { stitch.render(stitch.inner, 0xFFFFFF, it) { true } }
            val image = BitmapFactory.decodeFile(out.path)
            assertEquals(stitch.inner.width to stitch.inner.height, image.width to image.height)
            assertTrue("${stitch.inner}", image.width > 700 && image.height > 700)
        }
    }
}
