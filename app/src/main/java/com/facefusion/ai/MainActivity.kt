
package com.facefusion.ai

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val Background = Color(0xFF0B0D12)
private val SurfaceDark = Color(0xFF151922)
private val Accent = Color(0xFF9B87FF)
private val Muted = Color(0xFF9299A8)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Accent,
                    background = Background,
                    surface = SurfaceDark
                )
            ) {
                FaceFusionScreen()
            }
        }
    }
}

@Composable
fun FaceFusionScreen() {
    var sourceUri by remember { mutableStateOf<android.net.Uri?>(null) }
    var targetUri by remember { mutableStateOf<android.net.Uri?>(null) }
    var videoMode by remember { mutableStateOf(false) }

    val sourcePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        sourceUri = uri
    }

    val targetPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        targetUri = uri
    }

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = Background
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 18.dp),
            verticalArrangement = Arrangement.spacedBy(22.dp)
        ) {

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = Accent.copy(alpha = 0.15f)
                ) {
                    Icon(
                        Icons.Outlined.AutoAwesome,
                        contentDescription = null,
                        tint = Accent,
                        modifier = Modifier.padding(12.dp).size(26.dp)
                    )
                }

                Spacer(Modifier.width(12.dp))

                Column(Modifier.weight(1f)) {
                    Text(
                        "FaceFusion AI",
                        fontSize = 23.sp,
                        fontWeight = FontWeight.Bold,
                        color = Color.White
                    )
                    Text(
                        "Your creative face studio",
                        fontSize = 12.sp,
                        color = Muted
                    )
                }

                Icon(
                    Icons.Outlined.Settings,
                    contentDescription = "Settings",
                    tint = Muted,
                    modifier = Modifier.size(25.dp)
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(7.dp)) {
                Text(
                    "Create something amazing.",
                    color = Color.White,
                    fontSize = 27.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    "Choose your source face and target media.",
                    color = Muted,
                    fontSize = 14.sp
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SurfaceDark, RoundedCornerShape(16.dp))
                    .padding(5.dp),
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                ModeButton(
                    title = "Photo",
                    icon = Icons.Outlined.Image,
                    selected = !videoMode,
                    modifier = Modifier.weight(1f)
                ) {
                    videoMode = false
                    targetUri = null
                }

                ModeButton(
                    title = "Video",
                    icon = Icons.Outlined.Movie,
                    selected = videoMode,
                    modifier = Modifier.weight(1f)
                ) {
                    videoMode = true
                    targetUri = null
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    "01  SOURCE FACE",
                    color = Muted,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.5.sp
                )

                MediaCard(
                    title = "Choose source photo",
                    subtitle = "Select the face you want to use",
                    icon = Icons.Outlined.Face,
                    selected = sourceUri != null,
                    fileName = sourceUri?.lastPathSegment
                ) {
                    sourcePicker.launch(
                        PickVisualMediaRequest(
                            ActivityResultContracts.PickVisualMedia.ImageOnly
                        )
                    )
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    "02  TARGET ${if (videoMode) "VIDEO" else "PHOTO"}",
                    color = Muted,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.5.sp
                )

                MediaCard(
                    title = if (videoMode) "Choose target video" else "Choose target photo",
                    subtitle = if (videoMode)
                        "Select a video to edit"
                    else
                        "Select the photo to transform",
                    icon = if (videoMode) Icons.Outlined.Movie
                    else Icons.Outlined.Image,
                    selected = targetUri != null,
                    fileName = targetUri?.lastPathSegment
                ) {
                    targetPicker.launch(
                        PickVisualMediaRequest(
                            if (videoMode)
                                ActivityResultContracts.PickVisualMedia.VideoOnly
                            else
                                ActivityResultContracts.PickVisualMedia.ImageOnly
                        )
                    )
                }
            }

            if (videoMode && targetUri != null) {
                Surface(
                    color = SurfaceDark,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(16.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            Icons.Outlined.ContentCut,
                            contentDescription = null,
                            tint = Accent
                        )
                        Spacer(Modifier.width(12.dp))
                        Column {
                            Text(
                                "Video trimming",
                                color = Color.White,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                "Timeline trimming will be available in the next editor stage.",
                                color = Muted,
                                fontSize = 12.sp
                            )
                        }
                    }
                }
            }

            Surface(
                color = SurfaceDark,
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(17.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            Icons.Outlined.Tune,
                            contentDescription = null,
                            tint = Accent
                        )
                        Spacer(Modifier.width(9.dp))
                        Text(
                            "Processing settings",
                            color = Color.White,
                            fontWeight = FontWeight.SemiBold
                        )
                    }

                    Text(
                        "AI model and processing options will appear here.",
                        color = Muted,
                        fontSize = 13.sp
                    )
                }
            }

            Button(
                onClick = { },
                enabled = sourceUri != null && targetUri != null,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(56.dp),
                shape = RoundedCornerShape(16.dp)
            ) {
                Icon(Icons.Outlined.AutoAwesome, contentDescription = null)
                Spacer(Modifier.width(9.dp))
                Text(
                    "Start Face Swap",
                    fontWeight = FontWeight.Bold,
                    fontSize = 15.sp
                )
            }

            Text(
                "AI processing engine is being integrated.",
                color = Muted,
                fontSize = 11.sp,
                modifier = Modifier.align(Alignment.CenterHorizontally)
            )
        }
    }
}

@Composable
private fun ModeButton(
    title: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier.clickable(onClick = onClick),
        color = if (selected) Accent.copy(alpha = 0.2f)
        else Color.Transparent,
        shape = RoundedCornerShape(12.dp)
    ) {
        Row(
            modifier = Modifier.padding(vertical = 13.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                icon,
                contentDescription = null,
                tint = if (selected) Accent else Muted,
                modifier = Modifier.size(19.dp)
            )
            Spacer(Modifier.width(8.dp))
            Text(
                title,
                color = if (selected) Color.White else Muted,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun MediaCard(
    title: String,
    subtitle: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    selected: Boolean,
    fileName: String?,
    onClick: () -> Unit
) {
    Surface(
        color = SurfaceDark,
        shape = RoundedCornerShape(18.dp),
        modifier = Modifier
            .fillMaxWidth()
            .border(
                1.dp,
                if (selected) Accent.copy(alpha = 0.65f)
                else Color.White.copy(alpha = 0.07f),
                RoundedCornerShape(18.dp)
            )
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(17.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(
                color = Accent.copy(alpha = 0.13f),
                shape = RoundedCornerShape(13.dp)
            ) {
                Icon(
                    icon,
                    contentDescription = null,
                    tint = Accent,
                    modifier = Modifier.padding(13.dp).size(27.dp)
                )
            }

            Spacer(Modifier.width(14.dp))

            Column(Modifier.weight(1f)) {
                Text(
                    if (selected) "Selected" else title,
                    color = Color.White,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 14.sp
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    fileName ?: subtitle,
                    color = Muted,
                    fontSize = 11.sp,
                    maxLines = 2
                )
            }

            Icon(
                if (selected) Icons.Outlined.CheckCircle
                else Icons.Outlined.AddCircleOutline,
                contentDescription = null,
                tint = if (selected) Accent else Muted,
                modifier = Modifier.size(25.dp)
            )
        }
    }
}
