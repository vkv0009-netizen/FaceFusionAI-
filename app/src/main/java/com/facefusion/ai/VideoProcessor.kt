
package com.facefusion.ai

import android.content.Context
import android.net.Uri
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Video processing interface for FaceFusion AI.
 *
 * The actual decoder/encoder implementation will use this
 * interface so that UI progress and cancellation remain separate
 * from the AI face-swap processor.
 */
class VideoProcessor(
    private val context: Context,
    private val faceSwapProcessor: FaceSwapProcessor
) {

    data class VideoResult(
        val success: Boolean,
        val outputFile: File? = null,
        val message: String
    )

    private val cancelled = AtomicBoolean(false)

    @Volatile
    var isProcessing: Boolean = false
        private set

    fun cancel() {
        cancelled.set(true)
    }

    fun isCancelled(): Boolean {
        return cancelled.get()
    }

    fun resetCancellation() {
        cancelled.set(false)
    }

    /**
     * Processing entry point.
     *
     * The decoder and encoder implementation will be connected
     * here in the next stage.
     */
    suspend fun processVideo(
        videoUri: Uri,
        sourcePhoto: android.graphics.Bitmap,
        sourceFaceIndex: Int,
        trimStartPercent: Float = 0f,
        trimEndPercent: Float = 100f,
        onProgress: (Int) -> Unit = {}
    ): VideoResult {

        if (isProcessing) {
            return VideoResult(
                false,
                message = "Video processing is already running."
            )
        }

        if (trimStartPercent !in 0f..100f ||
            trimEndPercent !in 0f..100f ||
            trimStartPercent >= trimEndPercent
        ) {
            return VideoResult(
                false,
                message = "Invalid video trim range."
            )
        }

        resetCancellation()
        isProcessing = true

        return try {
            if (cancelled.get()) {
                return VideoResult(
                    false,
                    message = "Processing cancelled."
                )
            }

            val prepared = faceSwapProcessor.prepareVideoSource(
                sourcePhoto,
                sourceFaceIndex
            )

            if (!prepared.success) {
                return VideoResult(
                    false,
                    message = prepared.message
                )
            }

            onProgress(0)

            /*
             * Decoder, frame processing, video encoder,
             * original audio muxing and gallery export
             * are added in the next implementation stage.
             */

            VideoResult(
                false,
                message = "Video source prepared. Video encoder is not connected yet."
            )

        } catch (e: Exception) {
            VideoResult(
                false,
                message = "Video processing error: ${e.message ?: "Unknown error"}"
            )
        } finally {
            faceSwapProcessor.clearVideoSource()
            isProcessing = false
        }
    }
}
