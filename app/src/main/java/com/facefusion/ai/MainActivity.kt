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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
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

private val Bg = Color(0xFF090909)
private val Panel = Color(0xFF171717)
private val Panel2 = Color(0xFF222222)
private val Purple = Color(0xFFFF3434)
private val Muted = Color(0xFF929292)
private val Green = Color(0xFF55D68B)
private val AccentRed = Color(0xFFFF3434)
private val BorderDark = Color(0xFF303030)
private val TextPrimary = Color(0xFFF5F5F5)

private data class ModelSpec(
    val name: String,
    val purpose: String,
    val required: Boolean
)

private val modelSpecs = listOf(
    ModelSpec("inswapper_128.onnx", "Face swapping", true),
    ModelSpec("det_10g.onnx", "Face detection", true),
    ModelSpec("w600k_r50.onnx", "Face recognition / embedding", true),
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

    val videoProcessor = remember(context, processor) {
        VideoFaceSwapProcessor(context, processor)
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
    var tab by remember { mutableStateOf("Home") }

    var targetUri by remember { mutableStateOf<Uri?>(null) }
    var sourceUri by remember { mutableStateOf<Uri?>(null) }
    var videoUri by remember { mutableStateOf<Uri?>(null) }

    var targetBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var sourceBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var resultBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var resultPath by remember { mutableStateOf<String?>(null) }

    var targetFaces by remember {
        mutableStateOf<List<FaceDetector.Face>>(emptyList())
    }

    var sourceFaces by remember {
        mutableStateOf<List<FaceDetector.Face>>(emptyList())
    }

    var selectedTargetFaces by remember {
        mutableStateOf<Set<Int>>(emptySet())
    }

    var selectedSourceFace by remember {
        mutableIntStateOf(-1)
    }

    var facesDetected by remember {
        mutableStateOf(false)
    }

    var folderUri by remember {
        mutableStateOf(
            prefs.getString("models_tree", null)?.let { Uri.parse(it) }
        )
    }

    var detectedModels by remember {
        mutableStateOf<Set<String>>(emptySet())
    }

    var copiedModels by remember {
        mutableStateOf<Set<String>>(emptySet())
    }

    var scanText by remember {
        mutableStateOf("Choose a folder containing your AI models.")
    }

    var busy by remember { mutableStateOf(false) }
    var videoProgress by remember { mutableIntStateOf(0) }
    var videoOutputPath by remember { mutableStateOf<String?>(null) }
    var modelDialog by remember { mutableStateOf(false) }
    var settingsDialog by remember { mutableStateOf(false) }

    var trimStart by remember { mutableFloatStateOf(0f) }
    var trimEnd by remember { mutableFloatStateOf(100f) }

    // Added: video duration and one-frame swap preview.
    var videoDurationMs by remember { mutableStateOf(0L) }
    var swappedVideoPreview by remember { mutableStateOf<Bitmap?>(null) }

    var message by remember {
        mutableStateOf("Choose a target photo and a source photo.")
    }

    val snackbar = remember { SnackbarHostState() }

    fun clearDetection() {
        targetFaces = emptyList()
        sourceFaces = emptyList()
        selectedTargetFaces = emptySet()
        selectedSourceFace = -1
        facesDetected = false
        resultBitmap = null
        resultPath = null
    }

    val targetPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            targetUri = uri
            targetBitmap = null
            clearDetection()
            message = "Target photo selected."
        }
    }

    val sourcePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            sourceUri = uri
            sourceBitmap = null
            clearDetection()
            message = "Source photo selected."
        }
    }

    val videoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            videoUri = uri
            videoOutputPath = null
            videoProgress = 0
            videoDurationMs = 0L
            swappedVideoPreview = null
            trimStart = 0f
            trimEnd = 100f

            scope.launch {
                videoDurationMs = withContext(Dispatchers.IO) {
                    VideoFrameTools.getDurationMs(context, uri)
                }

                message = if (videoDurationMs > 0L) {
                    "Video loaded: ${VideoFrameTools.formatTime(videoDurationMs)}"
                } else {
                    "Could not read video duration."
                }
            }
        }
    }

    fun scanModels(uri: Uri) {
        scope.launch {
            busy = true

            val files = withContext(Dispatchers.IO) {
                DocumentFile.fromTreeUri(context, uri)
                    ?.listFiles()
                    ?.filter {
                        it.isFile &&
                            it.name?.endsWith(".onnx", true) == true
                    }
                    ?.mapNotNull { it.name }
                    ?.toSet() ?: emptySet()
            }

            detectedModels = files

            scanText = if (files.isEmpty()) {
                "No ONNX model files found."
            } else {
                "${files.size} ONNX model file(s) detected."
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

            scanModels(uri)
        }
    }

    LaunchedEffect(folderUri) {
        folderUri?.let { scanModels(it) }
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
                    containerColor = Color(0xFF101010)
                ) {
                    listOf("Home", "History", "Premium")
                        .forEachIndexed { index, name ->

                            NavigationBarItem(
                                selected = tab == name,
                                onClick = { tab = name },
                                icon = {
                                    Icon(
                                        when (index) {
                                            0 -> Icons.Default.Home
                                            1 -> Icons.Default.History
                                            else -> Icons.Default.Star
                                        },
                                        contentDescription = name
                                    )
                                },
                                label = {
                                    Text(name)
                                }
                            )
                        }
                }
            }
        ) { padding ->

            if (tab != "Home") {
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
            } else {

                Column(
                    Modifier
                        .fillMaxSize()
                        .padding(padding)
                        .background(
                            Brush.verticalGradient(
                                listOf(
                                    Color(0xFF181818),
                                    Bg
                                )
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
                            Modifier
                                .size(50.dp)
                                .clip(RoundedCornerShape(16.dp))
                                .background(
                                    Brush.linearGradient(
                                        listOf(
                                            AccentRed,
                                            Color(0xFF8B1111)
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
                                tint = AccentRed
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
                                    .height(48.dp)
                                    .clickable {
                                        if (name == "Models") {
                                            modelDialog = true
                                        } else {
                                            mode = name
                                        }
                                    },
                                shape = RoundedCornerShape(15.dp),
                                color = if (mode == name) Purple else Panel,
                                border = BorderStroke(
                                    1.dp,
                                    BorderDark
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
                    }

                    if (mode == "Photo") {

                        MediaCard(
                            title = "Target photo",
                            subtitle = "Photo where selected faces will be replaced",
                            uri = targetUri,
                            isVideo = false
                        ) {
                            targetPicker.launch(
                                androidx.activity.result.PickVisualMediaRequest(
                                    ActivityResultContracts.PickVisualMedia.ImageOnly
                                )
                            )
                        }

                        MediaCard(
                            title = "Source photo",
                            subtitle = "Choose a photo containing the face to use",
                            uri = sourceUri,
                            isVideo = false
                        ) {
                            sourcePicker.launch(
                                androidx.activity.result.PickVisualMediaRequest(
                                    ActivityResultContracts.PickVisualMedia.ImageOnly
                                )
                            )
                        }

                        Button(
                            onClick = {
                                if (targetUri == null || sourceUri == null) {
                                    message = "Select both photos first."
                                } else {
                                    scope.launch {
                                        busy = true
                                        clearDetection()
                                        message = "Loading AI models and detecting faces..."

                                        try {
                                            val loaded = withContext(Dispatchers.IO) {
                                                processor.load()
                                            }

                                            if (!loaded.success) {
                                                message = loaded.message
                                            } else {
                                                val bitmaps = withContext(Dispatchers.IO) {
                                                    val target = decodeBitmap(
                                                        context,
                                                        targetUri!!
                                                    )
                                                    val source = decodeBitmap(
                                                        context,
                                                        sourceUri!!
                                                    )
                                                    target to source
                                                }

                                                val target = bitmaps.first
                                                val source = bitmaps.second

                                                if (target == null || source == null) {
                                                    target?.recycle()
                                                    source?.recycle()
                                                    message = "Could not read one of the selected photos."
                                                } else {
                                                    targetBitmap = target
                                                    sourceBitmap = source

                                                    val detected = withContext(Dispatchers.IO) {
                                                        processor.detectFaces(target) to
                                                            processor.detectFaces(source)
                                                    }

                                                    targetFaces = detected.first
                                                    sourceFaces = detected.second
                                                    selectedTargetFaces = emptySet()
                                                    selectedSourceFace = -1
                                                    facesDetected = true

                                                    message =
                                                        "Found ${detected.first.size} target face(s) and ${detected.second.size} source face(s). Select faces below."
                                                }
                                            }
                                        } catch (e: Exception) {
                                            message =
                                                "Face detection failed: ${e.message ?: "Unknown error"}"
                                        } finally {
                                            busy = false
                                        }
                                    }
                                }
                            },
                            enabled = !busy &&
                                targetUri != null &&
                                sourceUri != null,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            shape = RoundedCornerShape(26.dp)
                        ) {
                            if (busy) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    color = Color.White,
                                    strokeWidth = 2.dp
                                )
                            } else {
                                Icon(Icons.Default.Search, null)
                            }

                            Spacer(Modifier.width(8.dp))

                            Text(
                                if (busy) "Detecting..." else "Detect Faces",
                                fontWeight = FontWeight.Bold
                            )
                        }

                        if (facesDetected) {

                            FaceSelectionSection(
                                title = "Choose ONE source face",
                                subtitle = "Select the person whose identity will be used.",
                                bitmap = sourceBitmap,
                                faces = sourceFaces,
                                selectedIndices = if (selectedSourceFace >= 0) {
                                    setOf(selectedSourceFace)
                                } else {
                                    emptySet()
                                },
                                multiple = false,
                                onSelectionChanged = { selected ->
                                    selectedSourceFace =
                                        selected.firstOrNull() ?: -1
                                }
                            )

                            FaceSelectionSection(
                                title = "Choose target faces",
                                subtitle = "Select every person you want to replace. Unselected people will be kept.",
                                bitmap = targetBitmap,
                                faces = targetFaces,
                                selectedIndices = selectedTargetFaces,
                                multiple = true,
                                onSelectionChanged = {
                                    selectedTargetFaces = it
                                }
                            )

                            Text(
                                "Source: ${
                                    if (selectedSourceFace >= 0) {
                                        "Face ${selectedSourceFace + 1} selected"
                                    } else {
                                        "No source face selected"
                                    }
                                } • Target: ${selectedTargetFaces.size} selected",
                                color = Muted,
                                fontSize = 12.sp
                            )

                            Button(
                                onClick = {
                                    val target = targetBitmap
                                    val source = sourceBitmap

                                    if (target == null || source == null) {
                                        message = "Please detect faces again."
                                    } else if (
                                        selectedSourceFace !in sourceFaces.indices
                                    ) {
                                        message = "Select exactly one source face."
                                    } else if (selectedTargetFaces.isEmpty()) {
                                        message = "Select at least one target face."
                                    } else {
                                        scope.launch {
                                            busy = true
                                            resultBitmap = null
                                            resultPath = null
                                            message = "Processing selected faces..."

                                            try {
                                                val processed = withContext(Dispatchers.IO) {
                                                    processor.processPhoto(
                                                        target,
                                                        source,
                                                        selectedTargetFaces,
                                                        selectedSourceFace
                                                    )
                                                }

                                                if (
                                                    processed.success &&
                                                    processed.bitmap != null
                                                ) {
                                                    resultBitmap = processed.bitmap
                                                    message = processed.message
                                                } else {
                                                    message = processed.message
                                                }
                                            } catch (e: Exception) {
                                                message =
                                                    "Face swap failed: ${e.message ?: "Unknown error"}"
                                            } finally {
                                                busy = false
                                            }
                                        }
                                    }
                                },
                                enabled = !busy &&
                                    facesDetected &&
                                    selectedSourceFace in sourceFaces.indices &&
                                    selectedTargetFaces.isNotEmpty(),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(56.dp),
                                shape = RoundedCornerShape(28.dp)
                            ) {
                                if (busy) {
                                    CircularProgressIndicator(
                                        modifier = Modifier.size(20.dp),
                                        color = Color.White,
                                        strokeWidth = 2.dp
                                    )
                                } else {
                                    Icon(Icons.Default.AutoAwesome, null)
                                }

                                Spacer(Modifier.width(8.dp))

                                Text(
                                    if (busy) "Processing..." else "Start Face Swap",
                                    fontSize = 17.sp,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }

                        if (resultBitmap != null) {
                            Surface(
                                color = Panel,
                                shape = RoundedCornerShape(20.dp),
                                border = BorderStroke(1.dp, BorderDark)
                            ) {
                                Column(
                                    Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(10.dp)
                                ) {
                                    Text(
                                        "Face swap result",
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 18.sp
                                    )

                                    AsyncImage(
                                        model = resultBitmap,
                                        contentDescription = "Face swap result",
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clip(RoundedCornerShape(14.dp)),
                                        contentScale = ContentScale.Fit
                                    )

                                    Text(
                                        resultPath
                                            ?: "Preview ready. Save your result below.",
                                        color = Muted,
                                        fontSize = 11.sp
                                    )

                                    Button(
                                        onClick = {
                                            val bitmap = resultBitmap

                                            if (bitmap != null) {
                                                scope.launch {
                                                    busy = true
                                                    val path = withContext(Dispatchers.IO) {
                                                        saveResult(context, bitmap)
                                                    }
                                                    resultPath = path
                                                    message = if (path != null) {
                                                        "Result saved: $path"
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
                                        Text("Save Result")
                                    }
                                }
                            }
                        }

                    } else if (mode == "Video") {

                        MediaCard(
                            title = "Target video",
                            subtitle = "Choose the video whose faces you want to replace",
                            uri = videoUri,
                            isVideo = true
                        ) {
                            videoPicker.launch(
                                androidx.activity.result.PickVisualMediaRequest(
                                    ActivityResultContracts.PickVisualMedia.VideoOnly
                                )
                            )
                        }

                        MediaCard(
                            title = "Source photo",
                            subtitle = "Choose the photo containing the replacement face",
                            uri = sourceUri,
                            isVideo = false
                        ) {
                            sourcePicker.launch(
                                androidx.activity.result.PickVisualMediaRequest(
                                    ActivityResultContracts.PickVisualMedia.ImageOnly
                                )
                            )
                        }

                        Button(
                            onClick = {
                                val selectedUri = sourceUri

                                if (selectedUri == null) {
                                    message = "Select a source photo first."
                                } else {
                                    scope.launch {
                                        busy = true
                                        sourceFaces = emptyList()
                                        selectedSourceFace = -1
                                        sourceBitmap = null

                                        try {
                                            val loaded = withContext(Dispatchers.IO) {
                                                processor.load()
                                            }

                                            if (!loaded.success) {
                                                message = loaded.message
                                            } else {
                                                val bitmap = withContext(Dispatchers.IO) {
                                                    decodeBitmap(context, selectedUri)
                                                }

                                                if (bitmap == null) {
                                                    message = "Could not read the source photo."
                                                } else {
                                                    val faces = withContext(Dispatchers.IO) {
                                                        processor.detectFaces(bitmap)
                                                    }

                                                    sourceBitmap = bitmap
                                                    sourceFaces = faces

                                                    message = if (faces.isEmpty()) {
                                                        "No faces found. Choose another source photo."
                                                    } else {
                                                        "${faces.size} face(s) detected. Select ONE source face."
                                                    }
                                                }
                                            }
                                        } catch (e: Exception) {
                                            message = "Detection error: ${e.message ?: "Unknown error"}"
                                        } finally {
                                            busy = false
                                        }
                                    }
                                }
                            },
                            enabled = !busy && sourceUri != null,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            shape = RoundedCornerShape(26.dp)
                        ) {
                            Icon(Icons.Default.Face, null)
                            Spacer(Modifier.width(8.dp))
                            Text("Detect Source Faces")
                        }

                        if (sourceFaces.isNotEmpty()) {
                            FaceSelectionSection(
                                title = "Choose ONE video source face",
                                subtitle = "This selected face will be used as the replacement identity.",
                                bitmap = sourceBitmap,
                                faces = sourceFaces,
                                selectedIndices = if (selectedSourceFace >= 0) {
                                    setOf(selectedSourceFace)
                                } else {
                                    emptySet()
                                },
                                multiple = false,
                                onSelectionChanged = { selected ->
                                    selectedSourceFace = selected.firstOrNull() ?: -1
                                }
                            )

                            Text(
                                if (selectedSourceFace >= 0) {
                                    "Source face ${selectedSourceFace + 1} selected."
                                } else {
                                    "Select one source face to continue."
                                },
                                color = Muted,
                                fontSize = 12.sp
                            )
                        }

                        VideoTrimPreview(
                            context = context,
                            videoUri = videoUri,
                            durationMs = videoDurationMs,
                            trimStartPercent = trimStart,
                            trimEndPercent = trimEnd,
                            onTrimChanged = { start, end ->
                                trimStart = start
                                trimEnd = end
                                swappedVideoPreview = null
                            },
                            swappedPreview = swappedVideoPreview,
                            busy = busy,
                            onPreviewSwap = { frame ->
                                val selectedSource = sourceBitmap
                                val selectedFace = selectedSourceFace

                                if (selectedSource == null) {
                                    message = "Select and detect a source face first."
                                } else if (selectedFace !in sourceFaces.indices) {
                                    message = "Select one source face first."
                                } else {
                                    scope.launch {
                                        busy = true
                                        swappedVideoPreview = null
                                        message = "Generating single-frame AI preview..."

                                        try {
                                            val result = withContext(Dispatchers.IO) {
                                                val loaded = processor.load()

                                                if (!loaded.success) {
                                                    FaceSwapProcessor.ProcessingResult(
                                                        false,
                                                        message = loaded.message
                                                    )
                                                } else {
                                                    val prepared =
                                                        processor.prepareVideoSource(
                                                            selectedSource,
                                                            selectedFace
                                                        )

                                                    if (!prepared.success) {
                                                        prepared
                                                    } else {
                                                        processor.processVideoFrame(frame)
                                                    }
                                                }
                                            }

                                            if (
                                                result.success &&
                                                result.bitmap != null
                                            ) {
                                                swappedVideoPreview = result.bitmap
                                                message = "Single-frame face swap preview ready."
                                            } else {
                                                message = result.message
                                            }
                                        } catch (e: Exception) {
                                            message =
                                                "Preview failed: ${e.message ?: "Unknown error"}"
                                        } finally {
                                            withContext(Dispatchers.IO) {
                                                processor.clearVideoSource()
                                            }
                                            busy = false
                                        }
                                    }
                                }
                            }
                        )

                        Button(
                            onClick = {
                                val selectedVideo = videoUri
                                val selectedSource = sourceBitmap
                                val selectedFace = selectedSourceFace

                                if (selectedVideo == null) {
                                    message = "Choose a target video first."
                                } else if (selectedSource == null) {
                                    message = "Detect source faces first."
                                } else if (selectedFace !in sourceFaces.indices) {
                                    message = "Select one source face."
                                } else if (trimEnd <= trimStart) {
                                    message = "Choose a valid trim range."
                                } else {
                                    scope.launch {
                                        busy = true
                                        videoProgress = 0
                                        videoOutputPath = null
                                        message = "Starting video face swap..."

                                        try {
                                            val result = withContext(Dispatchers.IO) {
                                                videoProcessor.process(
                                                    videoUri = selectedVideo,
                                                    sourcePhoto = selectedSource,
                                                    sourceFaceIndex = selectedFace,
                                                    trimStartPercent = trimStart,
                                                    trimEndPercent = trimEnd,
                                                    onProgress = { progress ->
                                                        scope.launch {
                                                            videoProgress = progress
                                                        }
                                                    }
                                                )
                                            }

                                            if (
                                                result.success &&
                                                result.outputPath != null
                                            ) {
                                                videoOutputPath = result.outputPath
                                                videoProgress = 100
                                                message =
                                                    "Video completed. ${result.processedFrames} frames processed."
                                            } else {
                                                message = result.message
                                            }
                                        } catch (e: Exception) {
                                            message =
                                                "Video processing failed: ${e.message ?: "Unknown error"}"
                                        } finally {
                                            busy = false
                                        }
                                    }
                                }
                            },
                            enabled = !busy &&
                                videoUri != null &&
                                sourceBitmap != null &&
                                selectedSourceFace in sourceFaces.indices &&
                                videoDurationMs > 0L,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(56.dp),
                            shape = RoundedCornerShape(28.dp)
                        ) {
                            Icon(Icons.Default.Movie, null)
                            Spacer(Modifier.width(8.dp))
                            Text(
                                "Start Video Face Swap",
                                fontWeight = FontWeight.Bold
                            )
                        }

                        if (busy && mode == "Video") {
                            LinearProgressIndicator(
                                progress = { videoProgress / 100f },
                                modifier = Modifier.fillMaxWidth(),
                                color = AccentRed
                            )

                            Text(
                                if (videoProgress > 0) {
                                    "Processing video: $videoProgress%"
                                } else {
                                    message
                                },
                                color = Muted,
                                fontSize = 12.sp
                            )

                            OutlinedButton(
                                onClick = {
                                    videoProcessor.cancel()
                                    message = "Cancellation requested..."
                                },
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Icon(Icons.Default.Close, null)
                                Spacer(Modifier.width(8.dp))
                                Text("Cancel Processing")
                            }
                        }

                        videoOutputPath?.let { path ->
                            Surface(
                                color = Panel,
                                shape = RoundedCornerShape(20.dp),
                                border = BorderStroke(1.dp, BorderDark)
                            ) {
                                Column(
                                    Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(10.dp)
                                ) {
                                    Text(
                                        "Processed Video",
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 18.sp
                                    )

                                    VideoPreview(Uri.fromFile(File(path)))

                                    Text(
                                        "Saved location:\n$path",
                                        color = Muted,
                                        fontSize = 11.sp
                                    )
                                }
                            }
                        }
                    } else {

                        Text(
                            "Manage your ONNX models using the model manager.",
                            color = Muted
                        )

                        Button(
                            onClick = { modelDialog = true },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Icon(Icons.Default.Memory, null)
                            Spacer(Modifier.width(8.dp))
                            Text("Open Model Manager")
                        }
                    }

                    Surface(
                        color = Panel,
                        shape = RoundedCornerShape(18.dp),
                        border = BorderStroke(1.dp, BorderDark)
                    ) {
                        Column(Modifier.padding(14.dp)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(
                                    Icons.Default.Memory,
                                    null,
                                    tint = AccentRed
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
                                "${copiedModels.size} model file(s) prepared in app storage",
                                color = Muted,
                                fontSize = 12.sp
                            )
                        }
                    }

                    if (busy) {
                        LinearProgressIndicator(
                            modifier = Modifier.fillMaxWidth(),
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

        if (modelDialog) {
            AlertDialog(
                onDismissRequest = { modelDialog = false },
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
                            "Select the folder containing your ONNX models. EMAP is extracted internally from the INSwapper model.",
                            color = Muted
                        )

                        Button(
                            onClick = {
                                folderPicker.launch(null)
                            },
                            modifier = Modifier.fillMaxWidth()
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
                                    folderUri?.let { scanModels(it) }
                                },
                                enabled = folderUri != null && !busy
                            ) {
                                Text("Rescan")
                            }
                        }

                        modelSpecs.forEach { spec ->
                            val found = detectedModels.any {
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
                                        Green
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
                                            if (spec.required) {
                                                " • required"
                                            } else {
                                                " • optional"
                                            },
                                        fontSize = 10.sp,
                                        color = Muted
                                    )
                                }

                                Text(
                                    if (found) "Found" else "Missing",
                                    fontSize = 11.sp,
                                    color = if (found) {
                                        Green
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
                            detectedModels.isNotEmpty() &&
                            !busy,
                        onClick = {
                            val selected = folderUri
                                ?: return@TextButton

                            scope.launch {
                                busy = true

                                val result = copyModels(
                                    context,
                                    selected,
                                    detectedModels
                                )

                                copiedModels = result.first
                                scanText = result.second
                                message = result.second

                                busy = false
                            }
                        }
                    ) {
                        Text(
                            if (busy) "Working..." else "Prepare models"
                        )
                    }
                },
                dismissButton = {
                    TextButton(
                        onClick = { modelDialog = false }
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
                        onClick = { settingsDialog = false }
                    ) {
                        Text("Done")
                    }
                }
            )
        }
    }
}
@Composable
private fun FaceSelectionSection(
    title: String,
    subtitle: String,
    bitmap: Bitmap?,
    faces: List<FaceDetector.Face>,
    selectedIndices: Set<Int>,
    multiple: Boolean,
    onSelectionChanged: (Set<Int>) -> Unit
) {
    Surface(
        color = Panel,
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, BorderDark)
    ) {
        Column(
            Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                title,
                fontWeight = FontWeight.Bold,
                fontSize = 17.sp
            )

            Text(
                subtitle,
                color = Muted,
                fontSize = 11.sp
            )

            if (faces.isEmpty()) {
                Text(
                    "No faces detected in this photo.",
                    color = Muted
                )
            } else {
                Text(
                    "${faces.size} face(s) detected. Tap a face to ${
                        if (multiple) "select or deselect" else "choose"
                    } it.",
                    color = Muted,
                    fontSize = 11.sp
                )

                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    itemsIndexed(faces) { index, face ->
                        val selected = index in selectedIndices

                        Column(
                            Modifier
                                .width(112.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(
                                    if (selected) {
                                        Color(0xFF501818)
                                    } else {
                                        Panel2
                                    }
                                )
                                .clickable {
                                    val updated = if (multiple) {
                                        if (selected) {
                                            selectedIndices - index
                                        } else {
                                            selectedIndices + index
                                        }
                                    } else {
                                        setOf(index)
                                    }

                                    onSelectionChanged(updated)
                                }
                                .padding(7.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            FaceThumbnail(
                                bitmap = bitmap,
                                face = face,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(100.dp)
                            )

                            Spacer(Modifier.height(5.dp))

                            Text(
                                "Face ${index + 1}",
                                fontWeight = FontWeight.SemiBold,
                                fontSize = 12.sp
                            )

                            Text(
                                if (selected) "Selected" else "Tap to select",
                                color = if (selected) Green else Muted,
                                fontSize = 10.sp
                            )

                            if (selected) {
                                Icon(
                                    Icons.Default.CheckCircle,
                                    null,
                                    tint = Green,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun FaceThumbnail(
    bitmap: Bitmap?,
    face: FaceDetector.Face,
    modifier: Modifier = Modifier
) {
    val crop = remember(bitmap, face) {
        if (bitmap == null || bitmap.isRecycled) {
            null
        } else {
            try {
                val paddingX =
                    (face.right - face.left) * 0.25f

                val paddingY =
                    (face.bottom - face.top) * 0.30f

                val left = (face.left - paddingX)
                    .toInt()
                    .coerceIn(0, bitmap.width - 1)

                val top = (face.top - paddingY)
                    .toInt()
                    .coerceIn(0, bitmap.height - 1)

                val right = (face.right + paddingX)
                    .toInt()
                    .coerceIn(left + 1, bitmap.width)

                val bottom = (face.bottom + paddingY)
                    .toInt()
                    .coerceIn(top + 1, bitmap.height)

                Bitmap.createBitmap(
                    bitmap,
                    left,
                    top,
                    right - left,
                    bottom - top
                )
            } catch (_: Exception) {
                null
            }
        }
    }

    if (crop != null) {
        AsyncImage(
            model = crop,
            contentDescription = "Detected face",
            modifier = modifier.clip(
                RoundedCornerShape(10.dp)
            ),
            contentScale = ContentScale.Crop
        )
    } else {
        Box(
            modifier.background(Panel2),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                Icons.Default.Face,
                null,
                tint = Muted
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
        ?.use {
            BitmapFactory.decodeStream(it)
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
            "Cannot access the selected models folder."

    val modelDirectory = File(
        context.filesDir,
        "models"
    )

    if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
        return@withContext emptySet<String>() to
            "Could not create the app models folder."
    }

    val copied = mutableSetOf<String>()
    val errors = mutableListOf<String>()

    for (name in names) {
        val document = source.findFile(name)

        if (document == null) {
            errors.add("$name: not found")
            continue
        }

        try {
            val destination = File(modelDirectory, name)

            context.contentResolver
                .openInputStream(document.uri)
                .use { input ->

                    if (input == null) {
                        throw IllegalStateException(
                            "Cannot read model file"
                        )
                    }

                    destination.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }

            if (destination.exists() && destination.length() > 0L) {
                copied.add(name)
            } else {
                errors.add("$name: copied file is empty")
            }

        } catch (e: Exception) {
            errors.add(
                "$name: ${e.message ?: "Copy failed"}"
            )
        }
    }

    val requiredMissing = modelSpecs
        .filter {
            it.required && it.name !in copied
        }
        .map {
            it.name
        }

    val summary = buildString {
        append("${copied.size} model file(s) copied.")

        if (requiredMissing.isNotEmpty()) {
            append("\nRequired models missing: ")
            append(requiredMissing.joinToString())
        }

        if (errors.isNotEmpty()) {
            append("\n")
            append(errors.joinToString("\n"))
        }
    }

    copied to summary
}

@Composable
private fun MediaCard(
    title: String,
    subtitle: String,
    uri: Uri?,
    isVideo: Boolean,
    onClick: () -> Unit
) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        color = Panel,
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, BorderDark)
    ) {
        Column(
            Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(Modifier.weight(1f)) {
                    Text(
                        title,
                        fontWeight = FontWeight.Bold,
                        fontSize = 17.sp
                    )

                    Text(
                        subtitle,
                        color = Muted,
                        fontSize = 11.sp
                    )
                }

                Icon(
                    Icons.Default.AddPhotoAlternate,
                    contentDescription = "Choose media",
                    tint = Purple
                )
            }

            if (uri != null) {
                if (isVideo) {
                    VideoPreview(uri)
                } else {
                    AsyncImage(
                        model = uri,
                        contentDescription = title,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 260.dp)
                            .clip(RoundedCornerShape(14.dp)),
                        contentScale = ContentScale.Fit
                    )
                }
            } else {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .height(125.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Panel2),
                    contentAlignment = Alignment.Center
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Icon(
                            Icons.Default.AddPhotoAlternate,
                            null,
                            tint = Muted,
                            modifier = Modifier.size(32.dp)
                        )

                        Spacer(Modifier.height(5.dp))

                        Text(
                            "Tap to choose",
                            color = Muted,
                            fontSize = 12.sp
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun VideoPreview(uri: Uri) {
    val context = LocalContext.current

    val player = remember(uri) {
        ExoPlayer.Builder(context)
            .build()
            .apply {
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
        factory = { viewContext ->
            PlayerView(viewContext).apply {
                this.player = player
                useController = true
            }
        },
        update = { view ->
            view.player = player
            view.useController = true
        },
        modifier = Modifier
            .fillMaxWidth()
            .height(220.dp)
            .clip(RoundedCornerShape(14.dp))
    )
}
