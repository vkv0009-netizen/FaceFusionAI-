
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.documentfile.provider.DocumentFile
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

private val Bg = Color(0xFF080B1B)
private val Panel = Color(0xFF171B38)
private val Panel2 = Color(0xFF20264A)
private val Purple = Color(0xFF8050FF)
private val Muted = Color(0xFFAAAED0)

private data class ModelSpec(
    val name: String,
    val purpose: String,
    val required: Boolean
)

private val modelSpecs = listOf(
    ModelSpec("inswapper_128.onnx", "Face swapping", true),
    ModelSpec("det_10g.onnx", "Face detection", true),
    ModelSpec("w600k_r50.onnx", "Face recognition / embedding", true),
    ModelSpec("emap.bin", "INSwapper embedding matrix", true),
    ModelSpec("2d106det.onnx", "2D facial landmarks", false),
    ModelSpec("1k3d68.onnx", "3D facial landmarks", false),
    ModelSpec("genderage.onnx", "Age and gender", false)
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            FaceFusionApp()
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun FaceFusionApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val processor = remember(context) {
        FaceSwapProcessor(context)
    }

    DisposableEffect(processor) {
        onDispose {
            processor.close()
        }
    }

    val prefs = remember {
        context.getSharedPreferences(
            "facefusion_models",
            Context.MODE_PRIVATE
        )
    }

    var mode by remember { mutableStateOf("Photo") }
    var target by remember { mutableStateOf<Uri?>(null) }
    var face by remember { mutableStateOf<Uri?>(null) }
    var video by remember { mutableStateOf<Uri?>(null) }

    var folderUri by remember {
        mutableStateOf(
            prefs.getString("models_tree", null)?.let(Uri::parse)
        )
    }

    var detected by remember {
        mutableStateOf<Set<String>>(emptySet())
    }

    var copied by remember {
        mutableStateOf<Set<String>>(emptySet())
    }

    var scanText by remember {
        mutableStateOf("Choose a folder containing your AI models.")
    }

    var busy by remember { mutableStateOf(false) }
    var modelDialog by remember { mutableStateOf(false) }
    var settingsDialog by remember { mutableStateOf(false) }
    var tab by remember { mutableStateOf("Home") }

    var trimStart by remember { mutableFloatStateOf(0f) }
    var trimEnd by remember { mutableFloatStateOf(100f) }

    var message by remember {
        mutableStateOf("Select a target and source face to begin.")
    }

    var resultBitmap by remember {
        mutableStateOf<Bitmap?>(null)
    }

    var resultPath by remember {
        mutableStateOf<String?>(null)
    }

    val snackbar = remember { SnackbarHostState() }

    val photoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) {
        target = it
        resultBitmap = null
        resultPath = null
    }

    val facePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) {
        face = it
    }

    val videoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) {
        video = it
    }

    fun scan(uri: Uri) {
        scope.launch {
            busy = true

            val files = withContext(Dispatchers.IO) {
                DocumentFile.fromTreeUri(context, uri)
                    ?.listFiles()
                    ?.filter {
                        it.isFile && (
                            it.name?.endsWith(".onnx", true) == true ||
                            it.name.equals("emap.bin", true)
                        )
                    }
                    ?.mapNotNull { it.name }
                    ?.toSet() ?: emptySet()
            }

            detected = files

            scanText = if (files.isEmpty()) {
                "No supported model files found."
            } else {
                "${files.size} supported file(s) detected."
            }

            busy = false
        }
    }

    val folderPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            try {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION or
                        android.content.Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )
            } catch (_: Exception) {
            }

            folderUri = uri
            prefs.edit()
                .putString("models_tree", uri.toString())
                .apply()

            scan(uri)
        }
    }

    LaunchedEffect(folderUri) {
        folderUri?.let { scan(it) }
    }

    LaunchedEffect(message) {
        snackbar.showSnackbar(message)
    }

    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = Purple,
            background = Bg,
            surface = Panel
        )
    ) {
        Scaffold(
            containerColor = Bg,
            snackbarHost = {
                SnackbarHost(snackbar)
            },
            bottomBar = {
                NavigationBar(
                    containerColor = Color(0xFF10142B)
                ) {
                    listOf(
                        "Home",
                        "Results",
                        "History",
                        "Premium"
                    ).forEachIndexed { i, name ->

                        NavigationBarItem(
                            selected = tab == name,
                            onClick = { tab = name },
                            icon = {
                                Icon(
                                    when (i) {
                                        0 -> Icons.Default.Home
                                        1 -> Icons.Default.Image
                                        2 -> Icons.Default.History
                                        else -> Icons.Default.Star
                                    },
                                    name
                                )
                            },
                            label = { Text(name) }
                        )
                    }
                }
            }
        ) { padding ->

            when (tab) {
                "Results" -> {
                    Column(
                        Modifier
                            .fillMaxSize()
                            .padding(padding)
                            .verticalScroll(rememberScrollState())
                            .padding(20.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        Text(
                            "Your Results",
                            fontSize = 26.sp,
                            fontWeight = FontWeight.Bold
                        )

                        if (resultBitmap != null) {
                            AsyncImage(
                                model = resultBitmap,
                                contentDescription = "Face swap result",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(18.dp)),
                                contentScale = ContentScale.Fit
                            )

                            Text(
                                "Face swap completed",
                                color = Color(0xFF48D69A)
                            )

                            Text(
                                resultPath ?: "",
                                color = Muted,
                                fontSize = 11.sp
                            )

                            Button(
                                onClick = {
                                    resultBitmap?.let { bitmap ->
                                        scope.launch {
                                            busy = true

                                            val path = withContext(
                                                Dispatchers.IO
                                            ) {
                                                saveResult(context, bitmap)
                                            }

                                            resultPath = path
                                            message = if (path != null) {
                                                "Result saved successfully."
                                            } else {
                                                "Could not save result."
                                            }

                                            busy = false
                                        }
                                    }
                                },
                                enabled = !busy,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Icon(Icons.Default.Save, null)
                                Spacer(Modifier.width(8.dp))
                                Text("Save Result Again")
                            }
                        } else {
                            Text(
                                "Your completed photo swaps will appear here.",
                                color = Muted
                            )
                        }
                    }
                }

                "History", "Premium" -> {
                    Column(
                        Modifier
                            .fillMaxSize()
                            .padding(padding)
                            .padding(24.dp)
                    ) {
                        Text(
                            tab,
                            fontSize = 26.sp,
                            fontWeight = FontWeight.Bold
                        )

                        Text(
                            "This section will be connected in a later update.",
                            color = Muted
                        )
                    }
                }

                else -> {
                    Column(
                        Modifier
                            .fillMaxSize()
                            .padding(padding)
                            .background(
                                Brush.verticalGradient(
                                    listOf(Color(0xFF10102C), Bg)
                                )
                            )
                            .verticalScroll(rememberScrollState())
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {

                        Row(
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(50.dp)
                                    .clip(RoundedCornerShape(16.dp))
                                    .background(
                                        Brush.linearGradient(
                                            listOf(
                                                Purple,
                                                Color(0xFF299BFF)
                                            )
                                        )
                                    ),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    Icons.Default.Face,
                                    null,
                                    tint = Color.White,
                                    modifier = Modifier.size(30.dp)
                                )
                            }

                            Spacer(Modifier.width(12.dp))

                            Column(Modifier.weight(1f)) {
                                Text(
                                    "FaceFusion AI",
                                    fontSize = 24.sp,
                                    fontWeight = FontWeight.Bold
                                )

                                Text(
                                    "Swap • Blend • Create",
                                    color = Muted,
                                    fontSize = 12.sp
                                )
                            }

                            IconButton(
                                onClick = { settingsDialog = true }
                            ) {
                                Icon(
                                    Icons.Default.Settings,
                                    "Settings",
                                    tint = Color(0xFFB9B4FF)
                                )
                            }
                        }

                        Row(
                            Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            listOf("Photo", "Video", "Models").forEach { name ->
                                Surface(
                                    Modifier
                                        .weight(1f)
                                        .height(50.dp)
                                        .clickable {
                                            if (name == "Models") {
                                                modelDialog = true
                                            } else {
                                                mode = name
                                            }
                                        },
                                    shape = RoundedCornerShape(16.dp),
                                    color = if (mode == name) Purple else Panel,
                                    border = BorderStroke(
                                        1.dp,
                                        Color(0xFF39345F)
                                    )
                                ) {
                                    Box(
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Text(
                                            name,
                                            fontWeight = FontWeight.SemiBold
                                        )
                                    }
                                }
                            }
                        }

                        if (mode == "Photo") {
                            MediaCard(
                                "Target photo",
                                "Photo where the face will be replaced",
                                target,
                                false
                            ) {
                                photoPicker.launch(
                                    androidx.activity.result.PickVisualMediaRequest(
                                        ActivityResultContracts.PickVisualMedia.ImageOnly
                                    )
                                )
                            }
                        } else {
                            MediaCard(
                                "Target video",
                                "Choose a video to preview",
                                video,
                                true
                            ) {
                                videoPicker.launch(
                                    androidx.activity.result.PickVisualMediaRequest(
                                        ActivityResultContracts.PickVisualMedia.VideoOnly
                                    )
                                )
                            }

                            Surface(
                                color = Panel,
                                shape = RoundedCornerShape(20.dp)
                            ) {
                                Column(Modifier.padding(14.dp)) {
                                    Text(
                                        "Video trim range",
                                        fontWeight = FontWeight.Bold
                                    )

                                    RangeSlider(
                                        value = trimStart..trimEnd,
                                        onValueChange = {
                                            trimStart = it.start
                                            trimEnd = it.endInclusive
                                        },
                                        valueRange = 0f..100f,
                                        enabled = video != null
                                    )

                                    Row(
                                        Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Text(
                                            "Start ${trimStart.toInt()}%",
                                            color = Muted
                                        )

                                        Text(
                                            "End ${trimEnd.toInt()}%",
                                            color = Muted
                                        )
                                    }

                                    Text(
                                        "Video processing is not connected yet.",
                                        color = Muted,
                                        fontSize = 11.sp
                                    )
                                }
                            }
                        }

                        MediaCard(
                            "Source face",
                            "Choose a clear face photo",
                            face,
                            false
                        ) {
                            facePicker.launch(
                                androidx.activity.result.PickVisualMediaRequest(
                                    ActivityResultContracts.PickVisualMedia.ImageOnly
                                )
                            )
                        }

                        Surface(
                            color = Panel,
                            shape = RoundedCornerShape(20.dp),
                            border = BorderStroke(
                                1.dp,
                                Color(0xFF35315F)
                            )
                        ) {
                            Column(Modifier.padding(15.dp)) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        Icons.Default.Memory,
                                        null,
                                        tint = Color(0xFFBDAAFF)
                                    )

                                    Spacer(Modifier.width(8.dp))

                                    Text(
                                        "AI Model Setup",
                                        fontWeight = FontWeight.Bold,
                                        modifier = Modifier.weight(1f)
                                    )

                                    TextButton(
                                        onClick = { modelDialog = true }
                                    ) {
                                        Text("Manage ›")
                                    }
                                }

                                Text(
                                    "${copied.size} file(s) prepared in app storage",
                                    color = Muted,
                                    fontSize = 12.sp
                                )
                            }
                        }

                        Button(
                            onClick = {
                                if (mode != "Photo") {
                                    message = "Video face swapping is not connected yet."
                                } else if (target == null) {
                                    message = "Select a target photo first."
                                } else if (face == null) {
                                    message = "Select a source face first."
                                } else {
                                    scope.launch {
                                        busy = true
                                        resultBitmap = null
                                        resultPath = null

                                        try {
                                            message = "Loading selected photos…"

                                            val bitmaps = withContext(
                                                Dispatchers.IO
                                            ) {
                                                val targetBitmap =
                                                    decodeBitmap(context, target!!)

                                                val sourceBitmap =
                                                    decodeBitmap(context, face!!)

                                                targetBitmap to sourceBitmap
                                            }

                                            val targetBitmap = bitmaps.first
                                            val sourceBitmap = bitmaps.second

                                            if (targetBitmap == null ||
                                                sourceBitmap == null
                                            ) {
                                                message = "Could not read one of the selected photos."
                                            } else {
                                                message = "Loading AI models…"

                                                val loaded = withContext(
                                                    Dispatchers.IO
                                                ) {
                                                    processor.load()
                                                }

                                                if (!loaded.success) {
                                                    message = loaded.message
                                                } else {
                                                    message = "Detecting faces and processing…"

                                                    val processed = withContext(
                                                        Dispatchers.IO
                                                    ) {
                                                        processor.processPhoto(
                                                            targetBitmap,
                                                            sourceBitmap
                                                        )
                                                    }

                                                    if (processed.success &&
                                                        processed.bitmap != null
                                                    ) {
                                                        resultBitmap = processed.bitmap

                                                        message = "Saving completed result…"

                                                        val path = withContext(
                                                            Dispatchers.IO
                                                        ) {
                                                            saveResult(
                                                                context,
                                                                processed.bitmap
                                                            )
                                                        }

                                                        resultPath = path
                                                        message = if (path != null) {
                                                            "Face swap completed and saved."
                                                        } else {
                                                            "Face swap completed, but saving failed."
                                                        }

                                                        tab = "Results"
                                                    } else {
                                                        message = processed.message
                                                    }
                                                }
                                            }

                                            targetBitmap?.recycle()
                                            sourceBitmap?.recycle()

                                        } catch (e: Exception) {
                                            message = e.message
                                                ?: "Face swap failed."
                                        } finally {
                                            busy = false
                                        }
                                    }
                                }
                            },
                            Modifier
                                .fillMaxWidth()
                                .height(56.dp),
                            enabled = !busy,
                            shape = RoundedCornerShape(28.dp)
                        ) {
                            if (busy) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(21.dp),
                                    strokeWidth = 2.dp,
                                    color = Color.White
                                )
                            } else {
                                Icon(
                                    Icons.Default.AutoAwesome,
                                    null
                                )
                            }

                            Spacer(Modifier.width(8.dp))

                            Text(
                                if (busy) "Processing…" else "Start Face Swap",
                                fontSize = 17.sp,
                                fontWeight = FontWeight.Bold
                            )
                        }

                        if (busy) {
                            LinearProgressIndicator(
                                Modifier.fillMaxWidth(),
                                color = Purple
                            )

                            Text(
                                message,
                                color = Muted,
                                fontSize = 12.sp
                            )
                        }
                    }
                }
            }
        }

        if (modelDialog) {
            AlertDialog(
                onDismissRequest = {
                    modelDialog = false
                },
                containerColor = Panel,
                title = {
                    Text("AI Model Manager")
                },
                text = {
                    Column(
                        Modifier
                            .heightIn(max = 430.dp)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            "Select the folder containing your ONNX models and emap.bin.",
                            color = Muted
                        )

                        Button(
                            onClick = {
                                folderPicker.launch(null)
                            },
                            Modifier.fillMaxWidth()
                        ) {
                            Icon(Icons.Default.FolderOpen, null)
                            Spacer(Modifier.width(8.dp))
                            Text("Select Models Folder")
                        }

                        Text(
                            folderUri?.lastPathSegment ?: "No folder selected",
                            color = Muted,
                            fontSize = 11.sp
                        )

                        Row(
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                scanText,
                                Modifier.weight(1f),
                                color = Muted,
                                fontSize = 12.sp
                            )

                            TextButton(
                                onClick = {
                                    folderUri?.let { scan(it) }
                                },
                                enabled = folderUri != null && !busy
                            ) {
                                Text("Rescan")
                            }
                        }

                        modelSpecs.forEach { spec ->
                            val found = detected.any {
                                it.equals(spec.name, true)
                            }

                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(Panel2)
                                    .padding(9.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(
                                    if (found) {
                                        Icons.Default.CheckCircle
                                    } else {
                                        Icons.Default.ErrorOutline
                                    },
                                    null,
                                    tint = if (found) {
                                        Color(0xFF48D69A)
                                    } else {
                                        Color(0xFFE7A64B)
                                    }
                                )

                                Spacer(Modifier.width(8.dp))

                                Column(Modifier.weight(1f)) {
                                    Text(
                                        spec.name,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )

                                    Text(
                                        spec.purpose +
                                            if (spec.required) " • required" else " • optional",
                                        fontSize = 10.sp,
                                        color = Muted
                                    )
                                }

                                Text(
                                    if (found) "Found" else "Missing",
                                    fontSize = 11.sp,
                                    color = if (found) {
                                        Color(0xFF48D69A)
                                    } else {
                                        Color(0xFFE7A64B)
                                    }
                                )
                            }
                        }
                    }
                },
                confirmButton = {
                    TextButton(
                        enabled = folderUri != null &&
                            detected.isNotEmpty() &&
                            !busy,
                        onClick = {
                            val selected = folderUri ?: return@TextButton

                            scope.launch {
                                busy = true

                                val result = withContext(Dispatchers.IO) {
                                    copyModels(
                                        context,
                                        selected,
                                        detected
                                    )
                                }

                                copied = result.first
                                scanText = result.second
                                message = result.second
                                busy = false
                            }
                        }
                    ) {
                        Text(
                            if (busy) "Working…" else "Prepare models"
                        )
                    }
                },
                dismissButton = {
                    TextButton(
                        onClick = {
                            modelDialog = false
                        }
                    ) {
                        Text("Close")
                    }
                }
            )
        }

        if (settingsDialog) {
            AlertDialog(
                onDismissRequest = {
                    settingsDialog = false
                },
                containerColor = Panel,
                title = {
                    Text("Settings")
                },
                text = {
                    Text(
                        "Models are stored in private app storage. Photo results are saved in the app's Pictures folder.",
                        color = Muted
                    )
                },
                confirmButton = {
                    TextButton(
                        onClick = {
                            settingsDialog = false
                        }
                    ) {
                        Text("Done")
                    }
                }
            )
        }
    }
}

private fun decodeBitmap(
    context: Context,
    uri: Uri
): Bitmap? {
    return context.contentResolver
        .openInputStream(uri)
        ?.use { input ->
            BitmapFactory.decodeStream(input)
        }
}

private fun saveResult(
    context: Context,
    bitmap: Bitmap
): String? {
    return try {
        val pictures = context.getExternalFilesDir(
            Environment.DIRECTORY_PICTURES
        ) ?: context.filesDir

        val directory = File(pictures, "FaceFusion")

        if (!directory.exists()) {
            directory.mkdirs()
        }

        val file = File(
            directory,
            "FaceFusion_${System.currentTimeMillis()}.jpg"
        )

        FileOutputStream(file).use { output ->
            bitmap.compress(
                Bitmap.CompressFormat.JPEG,
                100,
                output
            )
        }

        file.absolutePath
    } catch (_: Exception) {
        null
    }
}

private suspend fun copyModels(
    context: Context,
    folder: Uri,
    names: Set<String>
): Pair<Set<String>, String> = withContext(Dispatchers.IO) {

    val source = DocumentFile.fromTreeUri(context, folder)
        ?: return@withContext emptySet<String>() to
            "Cannot access selected folder."

    val destination = File(context.filesDir, "models")

    if (!destination.exists()) {
        destination.mkdirs()
    }

    val copied = mutableSetOf<String>()
    val errors = mutableListOf<String>()

    source.listFiles().forEach { doc ->
        val name = doc.name ?: return@forEach

        val supported = name.endsWith(".onnx", true) ||
            name.equals("emap.bin", true)

        if (!doc.isFile || !supported ||
            names.none { it.equals(name, true) }
        ) {
            return@forEach
        }

        try {
            val outputFile = File(destination, name)

            context.contentResolver
                .openInputStream(doc.uri)
                ?.use { input ->
                    FileOutputStream(outputFile).use { output ->
                        input.copyTo(output)
                    }
                } ?: throw IllegalStateException("Cannot read file")

            copied.add(name)

        } catch (_: Exception) {
            errors.add(name)
        }
    }

    copied to if (errors.isEmpty()) {
        "${copied.size} file(s) copied to private app storage."
    } else {
        "Copied ${copied.size}; failed: ${errors.joinToString()}"
    }
}

@Composable
private fun MediaCard(
    title: String,
    subtitle: String,
    uri: Uri?,
    video: Boolean,
    onPick: () -> Unit
) {
    Surface(
        Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        color = Panel,
        border = BorderStroke(1.dp, Color(0xFF34315D))
    ) {
        Column(
            Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(
                    if (video) Icons.Default.Movie else Icons.Default.Face,
                    null,
                    tint = Color(0xFFAAA2FF)
                )

                Spacer(Modifier.width(8.dp))

                Column(Modifier.weight(1f)) {
                    Text(
                        title,
                        fontWeight = FontWeight.Bold
                    )

                    Text(
                        subtitle,
                        color = Muted,
                        fontSize = 11.sp
                    )
                }

                TextButton(onClick = onPick) {
                    Text(if (uri == null) "Select ›" else "Change ›")
                }
            }

            if (uri != null && !video) {
                AsyncImage(
                    model = uri,
                    contentDescription = title,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(185.dp)
                        .clip(RoundedCornerShape(14.dp)),
                    contentScale = ContentScale.Crop
                )
            } else if (uri != null) {
                VideoPreview(uri)
            } else {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .height(100.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Panel2)
                        .clickable(onClick = onPick),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        "Tap to select ${if (video) "video" else "photo"}",
                        color = Muted
                    )
                }
            }
        }
    }
}

@Composable
private fun VideoPreview(uri: Uri) {
    val context = LocalContext.current

    val player = remember(uri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
            playWhenReady = false
        }
    }

    DisposableEffect(player) {
        onDispose {
            player.release()
        }
    }

    AndroidView(
        factory = { ctx ->
            PlayerView(ctx).apply {
                player = this@apply.player
                this.player = player
                useController = true
            }
        },
        update = {
            it.player = player
        },
        modifier = Modifier
            .fillMaxWidth()
            .height(190.dp)
            .clip(RoundedCornerShape(14.dp))
    )
}
