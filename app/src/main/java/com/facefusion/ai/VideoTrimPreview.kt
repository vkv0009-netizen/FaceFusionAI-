
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

@Composable
fun VideoTrimPreview(
    context: Context,
    videoUri: Uri?,
    durationMs: Long,
    trimStartPercent: Float,
    trimEndPercent: Float,
    onTrimChanged: (Float, Float) -> Unit,
    onPreviewSwap: (Bitmap) -> Unit,
    swappedPreview: Bitmap?,
    busy: Boolean
) {
    var originalFrame by remember(videoUri) {
        mutableStateOf<Bitmap?>(null)
    }

    var loadingFrame by remember {
        mutableStateOf(false)
    }

    val previewPercent = (trimStartPercent + trimEndPercent) / 2f
    val previewTimeMs = VideoFrameTools.getTimeFromPercent(
        durationMs,
        previewPercent
    )

    LaunchedEffect(videoUri, previewTimeMs) {
        val uri = videoUri

        if (uri == null || durationMs <= 0L) {
            originalFrame = null
            return@LaunchedEffect
        }

        delay(250)
        loadingFrame = true

        val frame = withContext(Dispatchers.IO) {
            VideoFrameTools.getFrame(
                context,
                uri,
                previewTimeMs
            )
        }

        originalFrame = frame
        loadingFrame = false
    }

    Surface(
        color = Color(0xFF171717),
        shape = RoundedCornerShape(20.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                "Video trim and frame preview",
                fontWeight = FontWeight.Bold,
                fontSize = 17.sp,
                color = Color.White
            )

            if (videoUri == null) {
                Text(
                    "Choose a target video to preview its frames.",
                    color = Color.LightGray,
                    fontSize = 12.sp
                )
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column {
                        Text(
                            "START",
                            color = Color.Gray,
                            fontSize = 10.sp
                        )
                        Text(
                            VideoFrameTools.formatTime(
                                VideoFrameTools.getTimeFromPercent(
                                    durationMs,
                                    trimStartPercent
                                )
                            ),
                            color = Color.White,
                            fontWeight = FontWeight.Bold
                        )
                    }

                    Column {
                        Text(
                            "END",
                            color = Color.Gray,
                            fontSize = 10.sp
                        )
                        Text(
                            VideoFrameTools.formatTime(
                                VideoFrameTools.getTimeFromPercent(
                                    durationMs,
                                    trimEndPercent
                                )
                            ),
                            color = Color.White,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }

                RangeSlider(
                    value = trimStartPercent..trimEndPercent,
                    onValueChange = {
                        onTrimChanged(
                            it.start,
                            it.endInclusive
                        )
                    },
                    valueRange = 0f..100f,
                    enabled = !busy && durationMs > 0L
                )

                Text(
                    "Preview position: ${
                        VideoFrameTools.formatTime(previewTimeMs)
                    }",
                    color = Color.LightGray,
                    fontSize = 12.sp
                )

                if (loadingFrame) {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                originalFrame?.let { frame ->
                    Text(
                        "Original video frame",
                        color = Color.White,
                        fontWeight = FontWeight.SemiBold
                    )

                    AsyncImage(
                        model = frame,
                        contentDescription = "Selected original video frame",
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 260.dp)
                            .clip(RoundedCornerShape(12.dp)),
                        contentScale = ContentScale.Fit
                    )

                    Button(
                        onClick = {
                            onPreviewSwap(frame)
                        },
                        enabled = !busy,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text("Preview Face Swap on This Frame")
                    }
                }

                swappedPreview?.let { bitmap ->
                    Text(
                        "Single-frame face swap result",
                        color = Color(0xFF55D68B),
                        fontWeight = FontWeight.Bold
                    )

                    AsyncImage(
                        model = bitmap,
                        contentDescription = "Single-frame face swap preview",
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 260.dp)
                            .clip(RoundedCornerShape(12.dp)),
                        contentScale = ContentScale.Fit
                    )
                }
            }
        }
    }
}
