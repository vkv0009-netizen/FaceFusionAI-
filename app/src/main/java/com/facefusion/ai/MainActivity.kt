package com.facefusion.ai

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.shape.RoundedCornerShape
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.runtime.DisposableEffect
import androidx.media3.common.MediaItem
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import coil.compose.AsyncImage

private val Bg = Color(0xFF080B1B)
private val Panel = Color(0xFF171B38)
private val Panel2 = Color(0xFF20264A)
private val Purple = Color(0xFF8050FF)
private val Blue = Color(0xFF299BFF)
private val Muted = Color(0xFFAAAED0)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { FaceFusionApp() }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun FaceFusionApp() {
    var mode by remember { mutableStateOf("Photo") }
    var target by remember { mutableStateOf<Uri?>(null) }
    var face by remember { mutableStateOf<Uri?>(null) }
    var video by remember { mutableStateOf<Uri?>(null) }
    var modelUri by remember { mutableStateOf<Uri?>(null) }
    var modelReady by remember { mutableStateOf(false) }
    var modelDialog by remember { mutableStateOf(false) }
    var settingsDialog by remember { mutableStateOf(false) }
    var activeTab by remember { mutableStateOf("Home") }
    var trimStart by remember { mutableFloatStateOf(0f) }
    var trimEnd by remember { mutableFloatStateOf(100f) }
    var message by remember { mutableStateOf("Choose a target and a face to begin.") }
    val snackbar = remember { SnackbarHostState() }

    val facePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { face = it }
    val targetImagePicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { target = it }
    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { video = it }
    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        modelUri = it
        modelReady = it != null
    }

    LaunchedEffect(message) { snackbar.showSnackbar(message) }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = Purple, secondary = Blue, background = Bg, surface = Panel,
        onBackground = Color.White, onSurface = Color.White
    )) {
        Scaffold(
            containerColor = Bg,
            snackbarHost = { SnackbarHost(snackbar) },
            bottomBar = {
                NavigationBar(containerColor = Color(0xFF10142B), contentColor = Color.White) {
                    listOf("Home", "Results", "History", "Premium").forEachIndexed { i, item ->
                        NavigationBarItem(
                            selected = activeTab == item,
                            onClick = { activeTab = item },
                            icon = {
                                Icon(
                                    when (i) {
                                        0 -> Icons.Default.Home
                                        1 -> Icons.Default.Image
                                        2 -> Icons.Default.History
                                        else -> Icons.Default.Star
                                    }, contentDescription = item
                                )
                            },
                            label = { Text(item) },
                            colors = NavigationBarItemDefaults.colors(
                                selectedIconColor = Color(0xFFD47BFF),
                                selectedTextColor = Color(0xFFD47BFF),
                                indicatorColor = Color(0xFF29204F),
                                unselectedIconColor = Muted,
                                unselectedTextColor = Muted
                            )
                        )
                    }
                }
            }
        ) { padding ->
            if (activeTab == "Home") {
                Column(
                    Modifier.fillMaxSize().padding(padding).background(
                        Brush.verticalGradient(listOf(Color(0xFF10102C), Bg, Color(0xFF080B1B)))
                    ).padding(horizontal = 16.dp)
                        .verticalScroll(androidx.compose.foundation.rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Row(
                        Modifier.fillMaxWidth().padding(top = 18.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            Modifier.size(54.dp).clip(RoundedCornerShape(18.dp))
                                .background(Brush.linearGradient(listOf(Purple, Blue))),
                            contentAlignment = Alignment.Center
                        ) { Icon(Icons.Default.Face, null, tint = Color.White, modifier = Modifier.size(32.dp)) }
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text("FaceFusion AI", fontSize = 25.sp, fontWeight = FontWeight.Bold)
                            Text("Swap  •  Blend  •  Create", color = Muted, fontSize = 13.sp)
                        }
                        IconButton(onClick = { settingsDialog = true }) {
                            Icon(Icons.Default.Settings, "Settings", tint = Color(0xFFB9B4FF), modifier = Modifier.size(28.dp))
                        }
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        listOf("Photo", "Video", "Model").forEach { item ->
                            val selected = mode == item
                            Surface(
                                modifier = Modifier.weight(1f).height(54.dp).clickable {
                                    mode = item
                                    if (item == "Model") modelDialog = true
                                },
                                shape = RoundedCornerShape(18.dp),
                                color = if (selected) Purple else Panel,
                                border = androidx.compose.foundation.BorderStroke(1.dp, if (selected) Color(0xFFB7A1FF) else Panel2)
                            ) {
                                Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
                                    Icon(
                                        when (item) { "Photo" -> Icons.Default.Image; "Video" -> Icons.Default.VideoLibrary; else -> Icons.Default.ViewInAr },
                                        null, tint = Color.White
                                    )
                                    Spacer(Modifier.width(7.dp))
                                    Text(item, fontWeight = FontWeight.SemiBold)
                                }
                            }
                        }
                    }

                    if (mode == "Video") {
                        MediaPickerCard(
                            title = "Target video",
                            subtitle = "Choose a video from Photos or Gallery",
                            uri = video,
                            video = true,
                            onPick = { videoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)) }
                        )
                        VideoTrimCard(
                            uri = video,
                            start = trimStart,
                            end = trimEnd,
                            onStart = { trimStart = it.coerceAtMost(trimEnd - 1f) },
                            onEnd = { trimEnd = it.coerceAtLeast(trimStart + 1f) }
                        )
                    } else if (mode == "Photo") {
                        MediaPickerCard(
                            title = "Select target photo",
                            subtitle = "The photo where the face will be replaced",
                            uri = target,
                            video = false,
                            onPick = { targetImagePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
                        )
                    }

                    MediaPickerCard(
                        title = "Select face",
                        subtitle = "Choose a clear face photo to use",
                        uri = face,
                        video = false,
                        onPick = { facePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
                    )

                    Surface(shape = RoundedCornerShape(22.dp), color = Panel, border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF35315F))) {
                        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(Icons.Default.Memory, null, tint = Color(0xFFBDAAFF))
                                Spacer(Modifier.width(9.dp))
                                Text("AI Model", fontWeight = FontWeight.Bold, fontSize = 17.sp, modifier = Modifier.weight(1f))
                                TextButton(onClick = { modelDialog = true }) { Text("Manage Models  ›", color = Color(0xFFD17BFF)) }
                            }
                            Row(
                                Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(Panel2).padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Box(Modifier.size(52.dp).clip(RoundedCornerShape(14.dp)).background(Purple), contentAlignment = Alignment.Center) {
                                    Icon(Icons.Default.AutoAwesome, null, tint = Color.White, modifier = Modifier.size(28.dp))
                                }
                                Spacer(Modifier.width(12.dp))
                                Column(Modifier.weight(1f)) {
                                    Text(if (modelReady) "Imported ONNX model" else "No AI model installed", fontWeight = FontWeight.SemiBold)
                                    Text(if (modelReady) "Model file selected" else "Import a compatible model to continue", color = if (modelReady) Color(0xFF48D69A) else Muted, fontSize = 12.sp)
                                }
                                Icon(if (modelReady) Icons.Default.CheckCircle else Icons.Default.Download, null, tint = if (modelReady) Color(0xFF48D69A) else Purple)
                            }
                        }
                    }

                    Button(
                        onClick = {
                            message = when {
                                mode == "Photo" && target == null -> "Select a target photo first."
                                mode == "Video" && video == null -> "Select a target video first."
                                face == null -> "Select a face photo first."
                                !modelReady -> "Import a compatible AI model first."
                                else -> "Selections are ready. AI processing engine is the next integration step."
                            }
                        },
                        modifier = Modifier.fillMaxWidth().height(60.dp),
                        shape = RoundedCornerShape(30.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = Color.Transparent),
                        contentPadding = PaddingValues(0.dp)
                    ) {
                        Box(Modifier.fillMaxSize().background(Brush.horizontalGradient(listOf(Purple, Color(0xFF5C50FF), Blue))), contentAlignment = Alignment.Center) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(Icons.Default.SwapHoriz, null)
                                Spacer(Modifier.width(9.dp))
                                Text("Start Face Swap", fontWeight = FontWeight.Bold, fontSize = 17.sp)
                            }
                        }
                    }
                    Spacer(Modifier.height(12.dp))
                }
            } else {
                Column(
                    Modifier.fillMaxSize().padding(padding).padding(24.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Text(activeTab, fontSize = 26.sp, fontWeight = FontWeight.Bold)
                    Text(
                        when (activeTab) {
                            "Results" -> "Your completed face-swap results will appear here."
                            "History" -> "Your recent projects will appear here."
                            else -> "Premium options can be added here later."
                        },
                        color = Muted
                    )
                }
            }
        }

        if (modelDialog) {
            AlertDialog(
                onDismissRequest = { modelDialog = false },
                containerColor = Panel,
                title = { Text("AI Model Manager") },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Import a compatible ONNX model file from your device.", color = Muted)
                        Text(if (modelReady) "Selected: ${modelUri?.lastPathSegment ?: "Model file"}" else "No model imported", color = if (modelReady) Color(0xFF48D69A) else Color.White)
                        Text("A model file alone is not enough: the face detection, alignment and swap pipeline must also be integrated.", color = Muted, fontSize = 12.sp)
                    }
                },
                confirmButton = {
                    TextButton(onClick = { modelPicker.launch(arrayOf("application/octet-stream", "application/onnx", "*/*")) }) {
                        Text("Import model")
                    }
                },
                dismissButton = { TextButton(onClick = { modelDialog = false }) { Text("Close") } }
            )
        }

        if (settingsDialog) {
            AlertDialog(
                onDismissRequest = { settingsDialog = false },
                containerColor = Panel,
                title = { Text("Settings") },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("Processing", fontWeight = FontWeight.Bold)
                        Text("Device: On-device processing (planned)", color = Muted)
                        Text("Output quality: High (planned)", color = Muted)
                        Text("Save location: Pictures/FaceFusion AI (planned)", color = Muted)
                        Text("Settings controls will be connected with the processing engine.", color = Muted, fontSize = 12.sp)
                    }
                },
                confirmButton = { TextButton(onClick = { settingsDialog = false }) { Text("Done") } }
            )
        }
    }
}

@Composable
private fun MediaPickerCard(
    title: String,
    subtitle: String,
    uri: Uri?,
    video: Boolean,
    onPick: () -> Unit
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(22.dp),
        color = Panel,
        border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF34315D))
    ) {
        Column(Modifier.padding(15.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(if (video) Icons.Default.Movie else Icons.Default.Face, null, tint = Color(0xFFAAA2FF))
                Spacer(Modifier.width(9.dp))
                Column(Modifier.weight(1f)) {
                    Text(title, fontWeight = FontWeight.Bold, fontSize = 17.sp)
                    Text(subtitle, color = Muted, fontSize = 11.sp)
                }
                TextButton(onClick = onPick) { Text(if (uri == null) "Select  ›" else "Change  ›") }
            }
            if (uri != null) {
                if (!video) {
                    AsyncImage(
                        model = uri, contentDescription = title,
                        modifier = Modifier.fillMaxWidth().height(190.dp).clip(RoundedCornerShape(16.dp)),
                        contentScale = ContentScale.Crop
                    )
                } else {
                    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Panel2).padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.PlayCircle, null, tint = Purple, modifier = Modifier.size(38.dp))
                        Spacer(Modifier.width(10.dp))
                        Text(uri.lastPathSegment ?: "Selected video", color = Color.White, maxLines = 2)
                    }
                }
            } else {
                Box(
                    Modifier.fillMaxWidth().height(112.dp).clip(RoundedCornerShape(16.dp))
                        .background(Panel2).clickable(onClick = onPick),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(if (video) Icons.Default.VideoLibrary else Icons.Default.AddPhotoAlternate, null, tint = Color(0xFF9E91FF), modifier = Modifier.size(32.dp))
                        Spacer(Modifier.height(5.dp))
                        Text("Tap to choose ${if (video) "video" else "photo"}", color = Muted, fontSize = 12.sp)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VideoTrimCard(
    uri: Uri?,
    start: Float,
    end: Float,
    onStart: (Float) -> Unit,
    onEnd: (Float) -> Unit
) {
    Surface(shape = RoundedCornerShape(22.dp), color = Panel, border = androidx.compose.foundation.BorderStroke(1.dp, Color(0xFF34315D))) {
        Column(Modifier.fillMaxWidth().padding(15.dp), verticalArrangement = Arrangement.spacedBy(9.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.ContentCut, null, tint = Color(0xFFB5A5FF))
                Spacer(Modifier.width(8.dp))
                Text("Video Trimming", fontWeight = FontWeight.Bold, fontSize = 17.sp)
            }
            if (uri != null) {
                VideoPlayer(uri)
            } else {
                Box(
                    Modifier.fillMaxWidth().height(145.dp).clip(RoundedCornerShape(15.dp)).background(Panel2),
                    contentAlignment = Alignment.Center
                ) {
                    Text("Select a video to preview and trim", color = Muted, fontSize = 12.sp)
                }
            }
            Text("Trim range", fontWeight = FontWeight.SemiBold)
            RangeSlider(
                value = start..end,
                onValueChange = { onStart(it.start); onEnd(it.endInclusive) },
                valueRange = 0f..100f,
                enabled = uri != null,
                colors = SliderDefaults.colors(thumbColor = Color.White, activeTrackColor = Purple)
            )
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text("Start ${start.toInt()}%", color = Muted, fontSize = 11.sp)
                Text("End ${end.toInt()}%", color = Muted, fontSize = 11.sp)
            }
            Text("Timeline controls are ready for the video playback and export engine integration.", color = Muted, fontSize = 11.sp)
        }
    }
}


@Composable
private fun VideoPlayer(uri: Uri) {
    val context = LocalContext.current
    val player = remember(uri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
            playWhenReady = false
        }
    }
    DisposableEffect(player) {
        onDispose { player.release() }
    }
    AndroidView(
        factory = { viewContext ->
            PlayerView(viewContext).apply {
                this.player = player
                useController = true
            }
        },
        update = { it.player = player },
        modifier = Modifier.fillMaxWidth().height(190.dp).clip(RoundedCornerShape(15.dp))
    )
}
