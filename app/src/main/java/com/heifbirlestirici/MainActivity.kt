package com.heifbirlestirici

import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.OpenMultipleDocuments
import androidx.activity.result.contract.ActivityResultContracts.PickMultipleVisualMedia
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.activity.viewModels
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.core.content.IntentCompat
import java.text.NumberFormat
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private val model: MergeViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (savedInstanceState == null) receive(intent)
        setContent {
            MaterialTheme(if (isSystemInDarkTheme()) DarkColors else LightColors) {
                Screen(model, ::view, ::share)
            }
            // Uzun birleştirmede ekran kapanıp işlem askıya alınmasın.
            val working = model.progress != null
            DisposableEffect(working) {
                if (working) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        receive(intent)
    }

    /** Galeri'den "Paylaş" ile gelen fotoğraflar. */
    private fun receive(intent: Intent) {
        val uris = when (intent.action) {
            Intent.ACTION_SEND ->
                listOfNotNull(IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java))
            Intent.ACTION_SEND_MULTIPLE ->
                IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java).orEmpty()
            else -> return
        }
        // Yalnızca başka uygulamaların paylaştığı içerik kabul edilir; dosya yolu değil.
        model.add(uris.filter { it.scheme == "content" })
    }

    private fun view(uri: Uri) = start(
        Intent(Intent.ACTION_VIEW).setDataAndType(uri, "image/png").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION),
    )

    private fun share(uri: Uri) = start(
        Intent.createChooser(
            Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, uri)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION),
            null,
        ),
    )

    private fun start(intent: Intent) = try {
        startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        model.error = R.string.error_no_viewer
    }
}

private val LightColors = lightColorScheme(
    primary = Color(0xFF0B6B5D), secondaryContainer = Color(0xFFCFE8E2), onSecondaryContainer = Color(0xFF08201C),
    background = Color(0xFFF4F6F5), surface = Color(0xFFF4F6F5), surfaceVariant = Color(0xFFDDE3E1),
    onSurfaceVariant = Color(0xFF4C5855),
)
private val DarkColors = darkColorScheme(
    primary = Color(0xFF5CC7B2), onPrimary = Color(0xFF08201C), secondaryContainer = Color(0xFF1F4A42),
    onSecondaryContainer = Color(0xFFCFE8E2), background = Color(0xFF121716), surface = Color(0xFF121716),
    surfaceVariant = Color(0xFF242C2A), onSurfaceVariant = Color(0xFFA5B1AD),
)

private val turkish = Locale.forLanguageTag("tr-TR")
private fun format(value: Number, digits: Int = 0) =
    NumberFormat.getNumberInstance(turkish).apply { maximumFractionDigits = digits }.format(value)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun Screen(model: MergeViewModel, onView: (Uri) -> Unit, onShare: (Uri) -> Unit) {
    val idle = model.progress == null
    val infos = model.photos.mapNotNull { it.info }
    val plan = layout(infos, model.direction, model.fit)
    val outputSize: Sized? = if (model.seamless) model.stitchArea else Place(0, 0, plan.width, plan.height)
    // Önizleme listenin başına sonradan eklenir; eklenince görünür olsun.
    val list = rememberLazyListState()
    val previewing = infos.size > 1
    LaunchedEffect(previewing, model.stitch) { list.scrollToItem(0) }
    Scaffold(
        topBar = { CenterAlignedTopAppBar(title = { Text(stringResource(R.string.app_name)) }) },
        bottomBar = { if (model.photos.isNotEmpty()) BottomBar(model, outputSize.takeIf { previewing }, onView, onShare) },
    ) { insets ->
        LazyColumn(
            Modifier.fillMaxSize().padding(insets).padding(horizontal = 16.dp), state = list,
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (previewing) {
                item("preview") {
                    val stitch = model.stitch
                    val area = model.stitchArea
                    if (!model.seamless) Preview(infos, plan, model.background)
                    else if (stitch != null && area != null) StitchPreview(stitch, area, model.background)
                }
                item("options") { Options(model, infos, idle) }
            } else if (model.photos.isEmpty()) {
                item("empty") { Empty() }
            }
            item("add") { AddButtons(idle, model::add) }
            itemsIndexed(model.photos, key = { _, photo -> photo.id }) { index, photo ->
                PhotoRow(photo, index, model.photos.lastIndex, idle, model)
            }
        }
    }
}

@Composable
private fun Empty() {
    Column(
        Modifier.fillMaxWidth().padding(top = 96.dp, bottom = 24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(stringResource(R.string.empty_title), style = MaterialTheme.typography.titleLarge, textAlign = TextAlign.Center)
        Text(
            stringResource(R.string.empty_body), textAlign = TextAlign.Center,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun AddButtons(enabled: Boolean, onAdd: (List<Uri>) -> Unit) {
    // Galeri seçicisi yalnızca HEIC gösterir; image/heif etiketli dosyalar için dosya seçici vardır.
    val gallery = rememberLauncherForActivityResult(PickMultipleVisualMedia(), onAdd)
    val files = rememberLauncherForActivityResult(OpenMultipleDocuments(), onAdd)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
            onClick = { gallery.launch(PickVisualMediaRequest(PickVisualMedia.SingleMimeType("image/heic"))) },
            enabled = enabled, modifier = Modifier.weight(1f),
        ) { Text(stringResource(R.string.from_gallery), maxLines = 1) }
        OutlinedButton(
            onClick = { files.launch(arrayOf("image/heic", "image/heif")) },
            enabled = enabled, modifier = Modifier.weight(1f),
        ) { Text(stringResource(R.string.from_files), maxLines = 1) }
    }
}

@Composable
private fun Preview(infos: List<PhotoInfo>, plan: Plan, background: Int) {
    val description = stringResource(R.string.preview)
    Canvas(
        Modifier.fillMaxWidth().height(260.dp).clip(RoundedCornerShape(12.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant).padding(10.dp)
            .semantics { contentDescription = description },
    ) {
        val scale = min(size.width / plan.width, size.height / plan.height)
        val left = (size.width - plan.width * scale) / 2
        val top = (size.height - plan.height * scale) / 2
        drawRect(Color(0xFF000000 or background.toLong()), Offset(left, top), Size(plan.width * scale, plan.height * scale))
        infos.zip(plan.places) { info, place ->
            // Kenarlar ayrı ayrı yuvarlanır ki komşu fotoğraflar arasında çizgi görünmesin.
            val x0 = (left + place.x * scale).roundToInt()
            val y0 = (top + place.y * scale).roundToInt()
            val x1 = (left + (place.x + place.width) * scale).roundToInt()
            val y1 = (top + (place.y + place.height) * scale).roundToInt()
            drawImage(
                info.thumbnail.asImageBitmap(), dstOffset = IntOffset(x0, y0),
                dstSize = IntSize(max(1, x1 - x0), max(1, y1 - y0)), filterQuality = FilterQuality.Medium,
            )
        }
    }
}

@Composable
private fun StitchPreview(stitch: Stitch, area: Place, background: Int) {
    val description = stringResource(R.string.preview)
    val image = remember(stitch) { stitch.preview.asImageBitmap() }
    Canvas(
        Modifier.fillMaxWidth().height(260.dp).clip(RoundedCornerShape(12.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant).padding(10.dp)
            .semantics { contentDescription = description },
    ) {
        val scale = min(size.width / area.width, size.height / area.height)
        val shown = IntSize(max(1, (area.width * scale).roundToInt()), max(1, (area.height * scale).roundToInt()))
        val corner = IntOffset(((size.width - shown.width) / 2).roundToInt(), ((size.height - shown.height) / 2).roundToInt())
        drawRect(Color(0xFF000000 or background.toLong()), Offset(corner.x.toFloat(), corner.y.toFloat()), Size(shown.width.toFloat(), shown.height.toFloat()))
        // Önizleme bütün tuvali kapsar; kırpılan bölüm oranla bulunur.
        val sx = image.width.toFloat() / stitch.full.width
        val sy = image.height.toFloat() / stitch.full.height
        val from = IntOffset((area.x * sx).roundToInt(), (area.y * sy).roundToInt())
        drawImage(
            image, from,
            IntSize(
                (area.width * sx).roundToInt().coerceIn(1, image.width - from.x),
                (area.height * sy).roundToInt().coerceIn(1, image.height - from.y),
            ),
            corner, shown, filterQuality = FilterQuality.Medium,
        )
    }
}

@Composable
private fun <T> Choice(options: List<Pair<T, Int>>, selected: T, enabled: Boolean, onSelect: (T) -> Unit) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        options.forEachIndexed { i, (value, label) ->
            SegmentedButton(
                selected = value == selected, onClick = { onSelect(value) }, enabled = enabled,
                shape = SegmentedButtonDefaults.itemShape(i, options.size),
            ) { Text(stringResource(label), maxLines = 1) }
        }
    }
}

@Composable
private fun Options(model: MergeViewModel, infos: List<PhotoInfo>, enabled: Boolean) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        val modes = listOf(Direction.HORIZONTAL to R.string.side_by_side, Direction.VERTICAL to R.string.stacked)
        if (BuildConfig.SEAMLESS) {
            // null: dikişsiz
            Choice(listOf<Pair<Direction?, Int>>(null to R.string.seamless) + modes, model.direction.takeUnless { model.seamless }, enabled) {
                if (it == null) model.chooseSeamless() else model.choose(it)
            }
        } else {
            Choice(modes, model.direction, enabled, model::choose)
        }
        if (model.seamless) StitchOptions(model, enabled) else FitOptions(model, infos, enabled)
        if (infos.distinctBy { it.colorKey }.size > 1) {
            Text(
                stringResource(R.string.mixed_colors, infos.first().colorLabel),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error,
            )
        }
    }
}

@Composable
private fun StitchOptions(model: MergeViewModel, enabled: Boolean) {
    val stitch = model.stitch
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        if (stitch == null) {
            Text(stringResource(R.string.seamless_hint), style = MaterialTheme.typography.bodySmall, color = muted)
            return@Column
        }
        val (text, color) = when {
            stitch.bent -> R.string.align_bent to MaterialTheme.colorScheme.primary
            stitch.error < 0.7 -> R.string.align_good to MaterialTheme.colorScheme.primary
            stitch.error < 2 -> R.string.align_fair to muted
            else -> R.string.align_poor to MaterialTheme.colorScheme.error
        }
        Text(stringResource(text, format(stitch.error, 2)), style = MaterialTheme.typography.bodySmall, color = color)
        if (stitch.inner != stitch.full) {
            Choice(listOf(false to R.string.keep_all, true to R.string.crop_edges), model.cropped, enabled, model::crop)
            if (!model.cropped) Gap(model, enabled)
        }
    }
}

@Composable
private fun Gap(model: MergeViewModel, enabled: Boolean) = Choice(
    listOf(0xFFFFFF to R.string.gap_white, 0x000000 to R.string.gap_black),
    model.background, enabled, model::chooseBackground,
)

@Composable
private fun FitOptions(model: MergeViewModel, infos: List<PhotoInfo>, enabled: Boolean) {
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        val sides = infos.map { if (model.direction == Direction.HORIZONTAL) it.height else it.width }
        if (sides.distinct().size > 1) {
            Text(stringResource(R.string.sizes_differ), Modifier.padding(top = 6.dp), style = MaterialTheme.typography.titleSmall)
            Choice(
                listOf(Fit.ORIGINAL to R.string.fit_original, Fit.ENLARGE to R.string.fit_enlarge),
                model.fit, enabled, model::choose,
            )
            if (model.fit == Fit.ORIGINAL) Gap(model, enabled)
            Text(
                stringResource(if (model.fit == Fit.ORIGINAL) R.string.fit_original_note else R.string.fit_enlarge_note),
                style = MaterialTheme.typography.bodySmall, color = muted,
            )
        }
    }
}

@Composable
private fun PhotoRow(photo: Photo, index: Int, last: Int, enabled: Boolean, model: MergeViewModel) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        val frame = Modifier.size(56.dp).clip(RoundedCornerShape(6.dp)).background(MaterialTheme.colorScheme.surfaceVariant)
        if (photo.info != null) {
            Image(photo.info.thumbnail.asImageBitmap(), null, frame, contentScale = ContentScale.Fit)
        } else {
            Box(frame)
        }
        Column(Modifier.weight(1f).padding(horizontal = 12.dp)) {
            Text(photo.name, maxLines = 1, overflow = TextOverflow.MiddleEllipsis)
            val info = photo.info
            Text(
                when {
                    photo.error != null -> stringResource(photo.error)
                    info != null -> stringResource(R.string.photo_facts, info.width, info.height, info.bits, info.colorLabel)
                    else -> stringResource(R.string.reading)
                },
                style = MaterialTheme.typography.bodySmall,
                color = if (photo.error != null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Tool("↑", stringResource(R.string.move_back, photo.name), enabled && index > 0) { model.move(index, index - 1) }
        Tool("↓", stringResource(R.string.move_forward, photo.name), enabled && index < last) { model.move(index, index + 1) }
        Tool("✕", stringResource(R.string.remove, photo.name), enabled) { model.remove(photo.id) }
    }
}

@Composable
private fun Tool(symbol: String, description: String, enabled: Boolean, onClick: () -> Unit) {
    TextButton(
        onClick, Modifier.size(44.dp).semantics { contentDescription = description }, enabled,
        contentPadding = PaddingValues(0.dp),
    ) { Text(symbol, style = MaterialTheme.typography.titleMedium) }
}

@Composable
private fun BottomBar(model: MergeViewModel, output: Sized?, onView: (Uri) -> Unit, onShare: (Uri) -> Unit) {
    Surface(color = MaterialTheme.colorScheme.surface) {
        Column(Modifier.navigationBarsPadding()) {
            HorizontalDivider()
            Column(Modifier.padding(16.dp, 10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                val progress = model.progress
                val saved = model.saved
                if (output != null) {
                    val depth = if (model.photos.any { (it.info?.bits ?: 8) > 8 }) 16 else 8
                    Text(
                        stringResource(
                            R.string.output_facts, format(output.width), format(output.height),
                            format(output.width.toDouble() * output.height / 1e6, 1), depth,
                        ),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
                model.error?.let { Text(stringResource(it, model.errorDetail), color = MaterialTheme.colorScheme.error) }
                when {
                    progress != null -> {
                        LinearProgressIndicator({ progress / 100f }, Modifier.fillMaxWidth())
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                stringResource(if (model.work == Work.ALIGN) R.string.aligning else R.string.merging, progress),
                                Modifier.weight(1f),
                            )
                            TextButton(model::cancel) { Text(stringResource(R.string.cancel)) }
                        }
                    }
                    saved != null -> {
                        Text(
                            stringResource(R.string.saved, format(saved.bytes / 1e6, 1)),
                            color = MaterialTheme.colorScheme.primary,
                        )
                        if (saved.gpuShare > 0) {
                            Text(
                                stringResource(R.string.gpu_share, saved.gpuShare),
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button({ onView(saved.uri) }, Modifier.weight(1f)) { Text(stringResource(R.string.open)) }
                            OutlinedButton({ onShare(saved.uri) }, Modifier.weight(1f)) { Text(stringResource(R.string.share)) }
                        }
                    }
                    else -> Button(model::merge, Modifier.fillMaxWidth(), enabled = model.ready) {
                        Text(stringResource(if (model.seamless && model.stitch == null) R.string.align else R.string.merge))
                    }
                }
            }
        }
    }
}
