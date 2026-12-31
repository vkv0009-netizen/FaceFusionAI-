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
                    message = failed.joinToString("\n") {
                        "${it.name}: ${it.error ?: "Loading failed"}"
                    }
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
                message = "All required models loaded."
            )

        } catch (e: OutOfMemoryError) {
            ProcessingResult(
                false,
                message = "Not enough memory to load AI models. Close other apps and try again."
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

        if (
            !engine.isReady() ||
            !engine.isEmapReady() ||
            !detector.isLoaded() ||
            !embedder.isLoaded()
        ) {
            return ProcessingResult(
                false,
                message = "AI models are not ready. Load models again."
            )
        }

        var alignedSource: Bitmap? = null
        var alignedTarget: Bitmap? = null
        var swappedFace: Bitmap? = null

        try {
            val sourceFaces = detector.detect(sourcePhoto)

            if (sourceFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in source photo."
                )
            }

            val targetFaces = detector.detect(targetPhoto)

            if (targetFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in target photo."
                )
            }

            val sourceFace = sourceFaces.maxByOrNull {
                (it.right - it.left) * (it.bottom - it.top)
            } ?: return ProcessingResult(
                false,
                message = "Could not select source face."
            )

            val targetFace = targetFaces.maxByOrNull {
                (it.right - it.left) * (it.bottom - it.top)
            } ?: return ProcessingResult(
                false,
                message = "Could not select target face."
            )

            alignedSource = FaceAlignment.align(
                sourcePhoto,
                sourceFace.landmarks,
                112
            )

            val sourceEmbedding = embedder.getEmbedding(
                alignedSource
            )

            alignedTarget = FaceAlignment.align(
                targetPhoto,
                targetFace.landmarks,
                128
            )

            swappedFace = engine.swapAlignedFace(
                alignedTarget,
                sourceEmbedding
            )

            val output = FaceAlignment.pasteBack(
                targetPhoto,
                swappedFace,
                targetFace.landmarks
            )

            return ProcessingResult(
                success = true,
                bitmap = output,
                message = "Face swap processing completed."
            )

        } catch (e: OutOfMemoryError) {
            return ProcessingResult(
                false,
                message = "Not enough memory to process these photos. Try smaller images."
            )

        } catch (e: Exception) {
            return ProcessingResult(
                false,
                message = e.message ?: "Face swap failed."
            )

        } finally {
            alignedSource?.recycle()
            alignedTarget?.recycle()
            swappedFace?.recycle()
        }
    }

    override fun close() {
        engine.close()
        detector.close()
        embedder.close()
    }
}
