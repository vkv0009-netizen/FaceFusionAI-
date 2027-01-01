package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import java.util.Locale

object VideoFrameTools {

    fun getDurationMs(
        context: Context,
        uri: Uri
    ): Long {
        val retriever = MediaMetadataRetriever()

        return try {
            retriever.setDataSource(context, uri)

            retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_DURATION
            )?.toLongOrNull() ?: 0L
        } finally {
            retriever.release()
        }
    }

    fun getFrame(
        context: Context,
        uri: Uri,
        timeMs: Long
    ): Bitmap? {
        val retriever = MediaMetadataRetriever()

        return try {
            retriever.setDataSource(context, uri)

            retriever.getFrameAtTime(
                timeMs.coerceAtLeast(0L) * 1000L,
                MediaMetadataRetriever.OPTION_CLOSEST
            )
        } finally {
            retriever.release()
        }
    }

    fun formatTime(timeMs: Long): String {
        val safe = timeMs.coerceAtLeast(0L)

        val minutes = safe / 60000L
        val seconds = (safe % 60000L) / 1000L
        val milliseconds = safe % 1000L

        return String.format(
            Locale.US,
            "%02d:%02d.%03d",
            minutes,
            seconds,
            milliseconds
        )
    }

    fun getTimeFromPercent(
        durationMs: Long,
        percent: Float
    ): Long {
        return (
            durationMs.coerceAtLeast(0L) *
                percent.coerceIn(0f, 100f) / 100f
            ).toLong()
    }
}
