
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

        if (
            modelsLoaded &&
            engine.isReady() &&
            engine.isEmapReady() &&
            detector.isLoaded() &&
            embedder.isLoaded()
        ) {
            return ProcessingResult(
                true,
                message = "AI models are already loaded."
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
                    message = "EMAP extraction failed: ${engine.getEmapError()}"
                )
            }

            if (!detector.isLoaded() && !detector.load()) {
                return ProcessingResult(
                    false,
                    message = "Could not initialize face detector."
                )
            }

            if (!embedder.isLoaded() && !embedder.load()) {
                return ProcessingResult(
                    false,
                    message = "Could not initialize face recognition model."
                )
            }

            modelsLoaded = true

            ProcessingResult(
                true,
                message = "All AI models loaded successfully."
            )

        } catch (e: Exception) {

            modelsLoaded = false

            ProcessingResult(
                false,
                message = "Model initialization error: ${e.message ?: "Unknown error"}"
            )
        }
    }

    fun detectFaces(bitmap: Bitmap): List<FaceDetector.Face> {
        checkReady()
        return detector.detect(bitmap)
    }

    private fun checkReady() {
        check(
            modelsLoaded &&
                engine.isReady() &&
                engine.isEmapReady() &&
                detector.isLoaded() &&
                embedder.isLoaded()
        ) {
            "AI models are not ready. Load models first."
        }
    }

    fun processPhoto(
        targetPhoto: Bitmap,
        sourcePhoto: Bitmap,
        selectedTargetFaceIndices: Set<Int> = emptySet(),
        sourceFaceIndex: Int = -1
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
                message = "AI models are not ready. Please load models first."
            )
        }

        var alignedSource: Bitmap? = null
        var working: Bitmap? = null

        try {

            // Detect faces in both images.
            val sourceFaces = detector.detect(sourcePhoto)
            val targetFaces = detector.detect(targetPhoto)

            if (sourceFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in source photo."
                )
            }

            if (targetFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in target photo."
                )
            }

            // Require exactly one manually selected source face.
            if (sourceFaceIndex !in sourceFaces.indices) {
                return ProcessingResult(
                    false,
                    message = "Please select exactly one source face."
                )
            }

            // Require at least one manually selected target face.
            if (selectedTargetFaceIndices.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "Please select at least one target face."
                )
            }

            // Reject invalid target indices.
            if (selectedTargetFaceIndices.any {
                    it !in targetFaces.indices
                }) {
                return ProcessingResult(
                    false,
                    message = "Invalid target face selection. Detect faces again."
                )
            }

            val indices = selectedTargetFaceIndices.toSortedSet()

            // Align the manually selected source face.
            val sourceAligned = FaceAlignment.align(
                sourcePhoto,
                sourceFaces[sourceFaceIndex].landmarks,
                112
            )

            alignedSource = sourceAligned

            // Extract source face embedding.
            val embedding = embedder.getEmbedding(sourceAligned)

            // Create editable output bitmap.
            val initialBitmap = targetPhoto.copy(
                Bitmap.Config.ARGB_8888,
                true
            )

            working = initialBitmap

            // Process only manually selected target faces.
            for (index in indices) {

                val face = targetFaces[index]

                val current = working
                    ?: return ProcessingResult(
                        false,
                        message = "Target image is unavailable."
                    )

                val alignedTarget = FaceAlignment.align(
                    current,
                    face.landmarks,
                    128
                )

                val swappedFace = try {

                    engine.swapAlignedFace(
                        alignedTarget,
                        embedding
                    )

                } finally {
                    alignedTarget.recycle()
                }

                val next = try {

                    FaceAlignment.pasteBack(
                        current,
                        swappedFace,
                        face.landmarks
                    )

                } finally {
                    swappedFace.recycle()
                }

                // Release the previous bitmap safely.
                current.recycle()

                // Store the newly processed image.
                working = next
            }

            // Transfer ownership of the final bitmap.
            val output = working
                ?: return ProcessingResult(
                    false,
                    message = "Face swap produced no output."
                )

            working = null

            return ProcessingResult(
                true,
                output,
                "Successfully swapped ${indices.size} selected face(s)."
            )

        } catch (e: OutOfMemoryError) {

            return ProcessingResult(
                false,
                message = "Not enough memory. Try smaller photos."
            )

        } catch (e: Exception) {

            return ProcessingResult(
                false,
                message = "Face swap error: ${e.message ?: "Unknown error"}"
            )

        } finally {

            alignedSource?.recycle()
            working?.recycle()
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
