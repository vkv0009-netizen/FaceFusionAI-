
package com.facefusion.ai

import android.graphics.Bitmap
import java.util.concurrent.atomic.AtomicBoolean

class VideoSwapProcessor(
    private val faceSwapProcessor: FaceSwapProcessor
) {

    data class FrameResult(
        val success: Boolean,
        val bitmap: Bitmap? = null,
        val message: String
    )

    private val cancelled = AtomicBoolean(false)

    fun cancel() {
        cancelled.set(true)
    }

    fun resetCancellation() {
        cancelled.set(false)
    }

    fun isCancelled(): Boolean {
        return cancelled.get()
    }

    /**
     * Processes one video frame.
     * All detected faces are replaced using the selected source face.
     */
    fun processFrame(
        frame: Bitmap,
        sourcePhoto: Bitmap,
        sourceFaceIndex: Int = 0
    ): FrameResult {

        if (cancelled.get()) {
            return FrameResult(
                false,
                message = "Video processing cancelled."
            )
        }

        if (frame.isRecycled || sourcePhoto.isRecycled) {
            return FrameResult(
                false,
                message = "Input image is unavailable."
            )
        }

        return try {
            val targetFaces = faceSwapProcessor.detectFaces(frame)

            if (targetFaces.isEmpty()) {
                return FrameResult(
                    true,
                    frame.copy(Bitmap.Config.ARGB_8888, false),
                    "No target face detected. Original frame retained."
                )
            }

            if (cancelled.get()) {
                return FrameResult(
                    false,
                    message = "Video processing cancelled."
                )
            }

            val result = faceSwapProcessor.processPhoto(
                targetPhoto = frame,
                sourcePhoto = sourcePhoto,
                selectedTargetFaceIndices = targetFaces.indices.toSet(),
                sourceFaceIndex = sourceFaceIndex
            )

            if (!result.success || result.bitmap == null) {
                FrameResult(
                    false,
                    message = result.message
                )
            } else {
                FrameResult(
                    true,
                    result.bitmap,
                    result.message
                )
            }

        } catch (e: Exception) {
            FrameResult(
                false,
                message = "Frame processing error: ${e.message ?: "Unknown error"}"
            )
        }
    }
}
