
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap

class FaceSwapProcessor(context: Context) : AutoCloseable {

    private val engine = FaceSwapEngine(context)
    private val detector = FaceDetector(context)
    private val embedder = FaceEmbedder(context)

    @Volatile
    private var modelsLoaded = false

    data class ProcessingResult(
        val success: Boolean,
        val bitmap: Bitmap? = null,
        val message: String
    )

    @Synchronized
    fun load(): ProcessingResult {
        // Do not reload models that are already initialized.
        if (
            modelsLoaded &&
            engine.isReady() &&
            engine.isEmapReady() &&
            detector.isLoaded() &&
            embedder.isLoaded()
        ) {
            return ProcessingResult(
                true,
                message = "AI models are already loaded and ready."
            )
        }

        modelsLoaded = false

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

            if (!engine.isReady()) {
                return ProcessingResult(
                    false,
                    message = "Required ONNX sessions were not initialized."
                )
            }

            if (!engine.isEmapReady()) {
                return ProcessingResult(
                    false,
                    message = "EMAP extraction failed from inswapper_128.onnx. The INSwapper model cannot perform face swapping without EMAP."
                )
            }

            if (!detector.isLoaded()) {
                if (!detector.load()) {
                    return ProcessingResult(
                        false,
                        message = "Could not initialize the face detector."
                    )
                }
            }

            if (!embedder.isLoaded()) {
                if (!embedder.load()) {
                    return ProcessingResult(
                        false,
                        message = "Could not initialize the face recognition model."
                    )
                }
            }

            if (
                !engine.isReady() ||
                !engine.isEmapReady() ||
                !detector.isLoaded() ||
                !embedder.isLoaded()
            ) {
                return ProcessingResult(
                    false,
                    message = "One or more AI models failed the final readiness check."
                )
            }

            modelsLoaded = true

            ProcessingResult(
                true,
                message = "All AI models loaded successfully. Ready to swap."
            )

        } catch (e: OutOfMemoryError) {
            modelsLoaded = false

            ProcessingResult(
                false,
                message = "Not enough memory to load AI models. Close other apps and try again."
            )

        } catch (e: Exception) {
            modelsLoaded = false

            ProcessingResult(
                false,
                message = "Model initialization error: ${e.message ?: "Unknown error"}"
            )
        }
    }

    fun processPhoto(
        targetPhoto: Bitmap,
        sourcePhoto: Bitmap
    ): ProcessingResult {

        if (
            !modelsLoaded ||
            !engine.isReady() ||
            !engine.isEmapReady() ||
            !detector.isLoaded() ||
            !embedder.isLoaded()
        ) {
            return ProcessingResult(
                false,
                message = "AI models are not ready. Please load models before swapping."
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
                true,
                output,
                "Face swap processing completed."
            )

        } catch (e: OutOfMemoryError) {
            return ProcessingResult(
                false,
                message = "Not enough memory to process these photos. Try smaller images."
            )

        } catch (e: Exception) {
            return ProcessingResult(
                false,
                message = "Face swap error: ${e.message ?: "Unknown error"}"
            )

        } finally {
            alignedSource?.recycle()
            alignedTarget?.recycle()
            swappedFace?.recycle()
        }
    }

    @Synchronized
    override fun close() {
        modelsLoaded = false
        engine.close()
        detector.close()
        embedder.close()
    }
}
