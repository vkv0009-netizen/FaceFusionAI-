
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

            val sourceIndex =
                if (sourceFaceIndex in sourceFaces.indices) {
                    sourceFaceIndex
                } else {
                    sourceFaces.indices.maxByOrNull {
                        faceArea(sourceFaces[it])
                    } ?: 0
                }

            val indices =
                if (selectedTargetFaceIndices.isEmpty()) {
                    targetFaces.indices.toSet()
                } else {
                    selectedTargetFaceIndices
                        .filter { it in targetFaces.indices }
                        .toSet()
                }

            if (indices.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "Select at least one target face."
                )
            }

            alignedSource = FaceAlignment.align(
                sourcePhoto,
                sourceFaces[sourceIndex].landmarks,
                112
            )

            val embedding = embedder.getEmbedding(alignedSource)

            working = targetPhoto.copy(
                Bitmap.Config.ARGB_8888,
                true
            )

            for (index in indices.sorted()) {
                val face = targetFaces[index]

                val alignedTarget = FaceAlignment.align(
                    working,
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
                        working,
                        swappedFace,
                        face.landmarks
                    )
                } finally {
                    swappedFace.recycle()
                }

                working?.recycle()
                working = next
            }

            val output = working
            working = null

            return ProcessingResult(
                true,
                output,
                "Swapped ${indices.size} selected face(s)."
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

    private fun faceArea(face: FaceDetector.Face): Float {
        return (face.right - face.left) *
            (face.bottom - face.top)
    }

    @Synchronized
    override fun close() {
        modelsLoaded = false
        engine.close()
        detector.close()
        embedder.close()
    }
}
