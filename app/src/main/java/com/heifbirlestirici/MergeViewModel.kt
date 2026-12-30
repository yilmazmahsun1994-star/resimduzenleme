package com.heifbirlestirici

import android.app.Application
import android.content.ContentValues
import android.net.Uri
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.provider.OpenableColumns
import androidx.annotation.StringRes
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class Photo(
    val id: Long,
    val uri: Uri,
    val name: String,
    val info: PhotoInfo? = null,
    @param:StringRes val error: Int? = null,
)

/** gpuShare: görselin GPU'da işlenen yüzdesi (yalnızca dikişsiz birleştirmede). */
data class Saved(val uri: Uri, val bytes: Long, val gpuShare: Int = 0)

enum class Work { ALIGN, MERGE }

class MergeViewModel(app: Application) : AndroidViewModel(app) {
    private val resolver = app.contentResolver
    private val decoding = Mutex() // tam boy fotoğraflar belleğe birer birer açılsın
    private var nextId = 0L

    @Volatile
    private var cancelled = false

    /** Ekran tamamen kapatıldı; süren iş yerel belleği kendisi bırakmalı. */
    @Volatile
    private var closed = false

    val photos = mutableStateListOf<Photo>()
    var direction by mutableStateOf(Direction.HORIZONTAL)
        private set
    var fit by mutableStateOf(Fit.ORIGINAL)
        private set
    var background by mutableStateOf(0xFFFFFF)
        private set

    var seamless by mutableStateOf(BuildConfig.SEAMLESS)
        private set

    /** Dikişsiz birleştirmede hizalama sonucu; fotoğraflar değişince silinir. */
    var stitch by mutableStateOf<Stitch?>(null)
        private set
    var cropped by mutableStateOf(false)
        private set
    var work by mutableStateOf(Work.MERGE)
        private set

    /** İş sürerken yüzde, yoksa null. */
    var progress by mutableStateOf<Int?>(null)
        private set
    var saved by mutableStateOf<Saved?>(null)
        private set

    @get:StringRes
    var error by mutableStateOf<Int?>(null)

    /** Hata metnine eklenecek fotoğraf adları. */
    var errorDetail by mutableStateOf("")
        private set

    /** Dikişsiz görselin kaydedilecek bölümü. */
    val stitchArea get() = stitch?.let { if (cropped) it.inner else it.full }

    val ready get() = photos.size > 1 && photos.all { it.info != null }

    fun add(uris: List<Uri>) {
        if (progress != null) return
        changed()
        dropStitch()
        for (uri in uris) {
            val id = nextId++
            photos += Photo(id, uri, uri.lastPathSegment.orEmpty())
            viewModelScope.launch {
                val loaded = withContext(Dispatchers.IO) { decoding.withLock { load(id, uri) } }
                val index = photos.indexOfFirst { it.id == id }
                if (index >= 0) photos[index] = loaded
            }
        }
    }

    fun move(from: Int, to: Int) = edit { photos.add(to, photos.removeAt(from)); dropStitch() }
    fun remove(id: Long) = edit { photos.removeAll { it.id == id }; dropStitch() }
    fun choose(value: Direction) = edit { direction = value; seamless = false }
    fun chooseSeamless() = edit { seamless = true }
    fun crop(value: Boolean) = edit { cropped = value }
    fun choose(value: Fit) = edit { fit = value }
    fun chooseBackground(value: Int) = edit { background = value }
    fun cancel() { cancelled = true }
    override fun onCleared() {
        closed = true
        cancel() // uygulama kapatıldıysa yarım kayıt bırakma
        if (progress == null) dropStitch() // sürüyorsa iş kendi kapatır
    }

    private fun dropStitch() {
        stitch?.close()
        stitch = null
    }

    private inline fun edit(change: () -> Unit) {
        if (progress != null) return
        change()
        changed()
    }

    private fun changed() {
        saved = null
        error = null
    }

    /** Birleştirip kaydeder; dikişsiz seçiliyse ve hizalama yoksa önce hizalayıp önizlemeyi gösterir. */
    fun merge() {
        val infos = photos.mapNotNull { it.info }
        if (progress != null || infos.size != photos.size || infos.size < 2) return
        val uris = photos.map { it.uri }
        val background = background
        if (!seamless) {
            val plan = layout(infos, direction, fit)
            run(Work.MERGE) {
                saved = withContext(Dispatchers.IO) {
                    save(plan.width, plan.height) { output ->
                        val inputs = mutableListOf<ParcelFileDescriptor>()
                        try {
                            uris.mapTo(inputs) { open(it) }
                            Engine.merge(inputs, plan, background, output, ::report)
                            0
                        } finally {
                            inputs.forEach { runCatching { it.close() } }
                        }
                    }
                }
            }
            return
        }
        val ready = stitch
        val area = stitchArea
        if (ready == null || area == null) {
            run(Work.ALIGN) { stitch = withContext(Dispatchers.IO) { align(uris) } }
        } else {
            run(Work.MERGE) {
                saved = withContext(Dispatchers.IO) {
                    try {
                        save(area.width, area.height) { ready.render(area, background, it, progress = ::report) }
                    } finally {
                        if (closed) ready.close()
                    }
                }
            }
        }
    }

    private fun run(kind: Work, body: suspend () -> Unit) {
        changed()
        cancelled = false
        work = kind
        progress = 0
        viewModelScope.launch {
            try {
                body()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                error = message(e)
                errorDetail = if ((e as? EngineException)?.code == EngineException.NO_OVERLAP) names(e.message) else ""
            } catch (_: OutOfMemoryError) {
                error = R.string.error_memory
            }
            progress = null
        }
    }

    /** "1,3" -> o sıradaki fotoğrafların adları */
    private fun names(indices: String?) =
        indices.orEmpty().split(",").mapNotNull { photos.getOrNull(it.toIntOrNull() ?: -1)?.name }.joinToString(", ")

    /** İş parçacığından gelen ilerleme; false dönerse iş durur. */
    private fun report(percent: Int): Boolean {
        viewModelScope.launch { if (progress != null) progress = percent }
        return !cancelled
    }

    // -------------------------------------------------------------- Arka plan işleri

    private fun open(uri: Uri): ParcelFileDescriptor =
        resolver.openFileDescriptor(uri, "r") ?: throw IOException("open")

    private fun load(id: Long, uri: Uri): Photo {
        val name = runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
                if (it.moveToFirst()) it.getString(0) else null
            }
        }.getOrNull() ?: uri.lastPathSegment.orEmpty()
        return try {
            Photo(id, uri, name, info = open(uri).use { Engine.inspect(it) })
        } catch (e: Exception) {
            Photo(id, uri, name, error = message(e) ?: R.string.error_decode)
        } catch (_: OutOfMemoryError) {
            Photo(id, uri, name, error = R.string.error_memory)
        }
    }

    private fun align(uris: List<Uri>): Stitch {
        val inputs = mutableListOf<ParcelFileDescriptor>()
        try {
            uris.mapTo(inputs) { open(it) }
            val result = Stitch.align(inputs, getApplication<Application>().cacheDir.path, ::report)
            if (closed) result.close()
            return result
        } finally {
            inputs.forEach { runCatching { it.close() } }
        }
    }

    /** PNG'yi ara dosya olmadan doğrudan Galeri'ye yazar; yarım kalan kayıt silinir. */
    private fun save(width: Int, height: Int, write: (ParcelFileDescriptor) -> Int): Saved {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.ROOT).format(Date())
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "Birlesik_${stamp}_${width}x$height.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/${getApplication<Application>().getString(R.string.folder)}")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val target = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: throw IOException("insert")
        try {
            val result = (resolver.openFileDescriptor(target, "rw") ?: throw IOException("create")).use { output ->
                val gpuShare = write(output)
                output.fileDescriptor.sync()
                Saved(target, output.statSize, gpuShare)
            }
            resolver.update(target, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
            return result
        } catch (e: Throwable) {
            resolver.delete(target, null, null)
            throw e
        }
    }

    @StringRes
    private fun message(e: Exception): Int? = when (e) {
        is EngineException -> when (e.code) {
            EngineException.NOT_HEIF -> R.string.error_not_heif
            EngineException.JPEG -> R.string.error_jpeg
            EngineException.MEMORY -> R.string.error_memory
            EngineException.IO -> R.string.error_io
            EngineException.CANCELLED -> null
            EngineException.NO_OVERLAP -> R.string.error_no_overlap
            EngineException.TILTED -> R.string.error_tilted
            else -> R.string.error_decode
        }
        else -> R.string.error_io // dosya silinmiş, izin kalkmış ya da depolama dolu
    }
}
