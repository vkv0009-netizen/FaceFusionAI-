
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap

class FaceSwapProcessor(context: Context) : AutoCloseable {

    private val engine = FaceSwapEngine(context)
    private val detector = FaceDetector(context)
    private val embedder = FaceEmbedder(context)

    data class ProcessingResult(
        val success: Boolean,
        val bitmap: Bitmap? = null,
        val message: String
    )

    fun load(): ProcessingResult {
        return try {
            val statuses = engine.loadModels()

            val failed = statuses.filter { !it.loaded }

            if (failed.isNotEmpty()) {
                return ProcessingResult(
                    false,
                    message = failed.joinToString {
                        "${it.name}: ${it.error}"
                    }
                )
            }

            if (!engine.isEmapReady()) {
                return ProcessingResult(
                    false,
                    message = "Missing or invalid emap.bin in models folder."
                )
            }

            if (!detector.load()) {
                return ProcessingResult(
                    false,
                    message = "Could not load det_10g.onnx."
                )
            }

            if (!embedder.load()) {
                return ProcessingResult(
                    false,
                    message = "Could not load w600k_r50.onnx."
                )
            }

            ProcessingResult(
                true,
                message = "All face-swap models loaded successfully."
            )

        } catch (e: Exception) {
            ProcessingResult(
                false,
                message = e.message ?: "Model initialization failed."
            )
        }
    }

    fun processPhoto(
        targetPhoto: Bitmap,
        sourcePhoto: Bitmap
    ): ProcessingResult {

        if (!engine.isReady() ||
            !engine.isEmapReady() ||
            !detector.isLoaded() ||
            !embedder.isLoaded()
        ) {
            return ProcessingResult(
                false,
                message = "Load all models before processing."
            )
        }

        return try {
            // Find source face.
            val sourceFaces = detector.detect(sourcePhoto)

            if (sourceFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in source photo."
                )
            }

            // Find target face.
            val targetFaces = detector.detect(targetPhoto)

            if (targetFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in target photo."
                )
            }

            // Use the largest detected source face.
            val sourceFace = sourceFaces.maxByOrNull {
                (it.right - it.left) * (it.bottom - it.top)
            } ?: return ProcessingResult(
                false,
                message = "Could not select source face."
            )

            // Use the largest detected target face.
            val targetFace = targetFaces.maxByOrNull {
                (it.right - it.left) * (it.bottom - it.top)
            } ?: return ProcessingResult(
                false,
                message = "Could not select target face."
            )

            // Align source face for ArcFace.
            val alignedSource = FaceAlignment.align(
                sourcePhoto,
                sourceFace.landmarks,
                112
            )

            // Generate source identity embedding.
            val sourceEmbedding = embedder.getEmbedding(
                alignedSource
            )

            // Align target face for INSwapper.
            val alignedTarget = FaceAlignment.align(
                targetPhoto,
                targetFace.landmarks,
                128
            )

            // Run actual INSwapper inference.
            val swappedFace = engine.swapAlignedFace(
                alignedTarget,
                sourceEmbedding
            )

            // Paste swapped face back into target.
            val output = FaceAlignment.pasteBack(
                targetPhoto,
                swappedFace,
                targetFace.landmarks
            )

            alignedSource.recycle()
            alignedTarget.recycle()
            swappedFace.recycle()

            ProcessingResult(
                success = true,
                bitmap = output,
                message = "Face swap processing completed."
            )

        } catch (e: Exception) {
            ProcessingResult(
                success = false,
                message = e.message ?: "Face swap failed."
            )
        }
    }

    override fun close() {
        engine.close()
        detector.close()
        embedder.close()
    }
}
