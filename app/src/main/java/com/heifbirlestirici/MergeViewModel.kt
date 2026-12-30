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

data class Saved(val uri: Uri, val bytes: Long)

class MergeViewModel(app: Application) : AndroidViewModel(app) {
    private val resolver = app.contentResolver
    private val decoding = Mutex() // tam boy fotoğraflar belleğe birer birer açılsın
    private var nextId = 0L

    @Volatile
    private var cancelled = false

    val photos = mutableStateListOf<Photo>()
    var direction by mutableStateOf(Direction.HORIZONTAL)
        private set
    var fit by mutableStateOf(Fit.ORIGINAL)
        private set
    var background by mutableStateOf(0xFFFFFF)
        private set

    /** Birleştirme sürerken yüzde, yoksa null. */
    var progress by mutableStateOf<Int?>(null)
        private set
    var saved by mutableStateOf<Saved?>(null)
        private set

    @get:StringRes
    var error by mutableStateOf<Int?>(null)

    val ready get() = photos.size > 1 && photos.all { it.info != null }

    fun add(uris: List<Uri>) {
        if (progress != null) return
        changed()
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

    fun move(from: Int, to: Int) = edit { photos.add(to, photos.removeAt(from)) }
    fun remove(id: Long) = edit { photos.removeAll { it.id == id } }
    fun choose(value: Direction) = edit { direction = value }
    fun choose(value: Fit) = edit { fit = value }
    fun chooseBackground(value: Int) = edit { background = value }
    fun cancel() { cancelled = true }
    override fun onCleared() = cancel() // uygulama kapatıldıysa yarım kayıt bırakma

    private inline fun edit(change: () -> Unit) {
        if (progress != null) return
        change()
        changed()
    }

    private fun changed() {
        saved = null
        error = null
    }

    fun merge() {
        val infos = photos.mapNotNull { it.info }
        if (progress != null || infos.size != photos.size || infos.size < 2) return
        val uris = photos.map { it.uri }
        val plan = layout(infos, direction, fit)
        changed()
        cancelled = false
        progress = 0
        viewModelScope.launch {
            try {
                saved = withContext(Dispatchers.IO) { save(uris, plan, background) }
            } catch (e: Exception) {
                error = message(e)
            }
            progress = null
        }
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

    /** PNG'yi ara dosya olmadan doğrudan Galeri'ye yazar; yarım kalan kayıt silinir. */
    private fun save(uris: List<Uri>, plan: Plan, background: Int): Saved {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.ROOT).format(Date())
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "Birlesik_${stamp}_${plan.width}x${plan.height}.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/HEIF Birleştirici")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val target = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: throw IOException("insert")
        val inputs = mutableListOf<ParcelFileDescriptor>()
        try {
            uris.mapTo(inputs) { open(it) }
            val size = (resolver.openFileDescriptor(target, "rw") ?: throw IOException("create")).use { output ->
                Engine.merge(inputs, plan, background, output) { percent ->
                    viewModelScope.launch { if (progress != null) progress = percent }
                    !cancelled
                }
                output.fileDescriptor.sync()
                output.statSize
            }
            resolver.update(target, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
            return Saved(target, size)
        } catch (e: Throwable) {
            resolver.delete(target, null, null)
            throw e
        } finally {
            inputs.forEach { runCatching { it.close() } }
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
            else -> R.string.error_decode
        }
        else -> R.string.error_io // dosya silinmiş, izin kalkmış ya da depolama dolu
    }
}
