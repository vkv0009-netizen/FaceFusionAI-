
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap

class FaceSwapProcessor(context: Context) : AutoCloseable {

    private val engine = FaceSwapEngine(context)
    private val detector = FaceDetector(context)
    private val embedder = FaceEmbedder(context)

    @Volatile
    private var modelsLoaded = false

    @Volatile
    private var videoSourceEmbedding: FloatArray? = null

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
        videoSourceEmbedding = null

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

    /**
     * Process a photo using the selected source and target faces.
     */
    fun processPhoto(
        targetPhoto: Bitmap,
        sourcePhoto: Bitmap,
        selectedTargetFaceIndices: Set<Int> = emptySet(),
        sourceFaceIndex: Int = -1
    ): ProcessingResult {

        if (!isReady()) {
            return ProcessingResult(
                false,
                message = "AI models are not ready. Please load models first."
            )
        }

        var alignedSource: Bitmap? = null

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

            if (sourceFaceIndex !in sourceFaces.indices) {
                return ProcessingResult(
                    false,
                    message = "Please select exactly one source face."
                )
            }

            if (selectedTargetFaceIndices.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "Please select at least one target face."
                )
            }

            if (selectedTargetFaceIndices.any {
                    it !in targetFaces.indices
                }) {
                return ProcessingResult(
                    false,
                    message = "Invalid target face selection. Detect faces again."
                )
            }

            alignedSource = FaceAlignment.align(
                sourcePhoto,
                sourceFaces[sourceFaceIndex].landmarks,
                112
            )

            val embedding = embedder.getEmbedding(alignedSource)

            return swapUsingEmbedding(
                targetPhoto,
                targetFaces,
                selectedTargetFaceIndices,
                embedding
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
        }
    }

    /**
     * Prepare the source identity once before video processing.
     */
    @Synchronized
    fun prepareVideoSource(
        sourcePhoto: Bitmap,
        sourceFaceIndex: Int
    ): ProcessingResult {

        if (!isReady()) {
            return ProcessingResult(
                false,
                message = "AI models are not ready. Load models first."
            )
        }

        videoSourceEmbedding = null

        var alignedSource: Bitmap? = null

        try {
            val sourceFaces = detector.detect(sourcePhoto)

            if (sourceFaces.isEmpty()) {
                return ProcessingResult(
                    false,
                    message = "No face found in source photo."
                )
            }

            if (sourceFaceIndex !in sourceFaces.indices) {
                return ProcessingResult(
                    false,
                    message = "Invalid source face selection."
                )
            }

            alignedSource = FaceAlignment.align(
                sourcePhoto,
                sourceFaces[sourceFaceIndex].landmarks,
                112
            )

            val embedding = embedder.getEmbedding(alignedSource)

            videoSourceEmbedding = embedding.copyOf()

            return ProcessingResult(
                true,
                message = "Video source face prepared successfully."
            )

        } catch (e: Exception) {
            videoSourceEmbedding = null

            return ProcessingResult(
                false,
                message = "Source preparation error: ${e.message ?: "Unknown error"}"
            )
        } finally {
            alignedSource?.recycle()
        }
    }

    /**
     * Process one video frame.
     *
     * selectedTargetFaceIndices:
     * - null = swap every detected face (existing behaviour).
     * - empty set = do not swap any face.
     * - non-empty set = swap only the specified detected faces.
     *
     * Indices refer to the detector's results for THIS frame.
     */
    fun processVideoFrame(
        frame: Bitmap,
        selectedTargetFaceIndices: Set<Int>? = null
    ): ProcessingResult {

        if (!isReady()) {
            return ProcessingResult(
                false,
                message = "AI models are not ready."
            )
        }

        val embedding = videoSourceEmbedding?.copyOf()
            ?: return ProcessingResult(
                false,
                message = "Prepare the video source face first."
            )

        return try {
            val targetFaces = detector.detect(frame)

            if (targetFaces.isEmpty()) {
                return ProcessingResult(
                    true,
                    frame.copy(Bitmap.Config.ARGB_8888, false),
                    "No face detected. Original frame retained."
                )
            }

            val indicesToSwap = selectedTargetFaceIndices
                ?: targetFaces.indices.toSet()

            if (indicesToSwap.isEmpty()) {
                return ProcessingResult(
                    true,
                    frame.copy(Bitmap.Config.ARGB_8888, false),
                    "No target faces selected. Original frame retained."
                )
            }

            if (indicesToSwap.any { it !in targetFaces.indices }) {
                return ProcessingResult(
                    false,
                    message = "Invalid video target face selection."
                )
            }

            swapUsingEmbedding(
                frame,
                targetFaces,
                indicesToSwap,
                embedding
            )

        } catch (e: OutOfMemoryError) {
            ProcessingResult(
                false,
                message = "Not enough memory to process video frame."
            )
        } catch (e: Exception) {
            ProcessingResult(
                false,
                message = "Video frame error: ${e.message ?: "Unknown error"}"
            )
        }
    }

    private fun swapUsingEmbedding(
        targetPhoto: Bitmap,
        targetFaces: List<FaceDetector.Face>,
        selectedIndices: Set<Int>,
        embedding: FloatArray
    ): ProcessingResult {

        var working: Bitmap? = null

        try {
            val initial = targetPhoto.copy(
                Bitmap.Config.ARGB_8888,
                true
            )

            working = initial

            for (index in selectedIndices.sorted()) {

                if (index !in targetFaces.indices) {
                    return ProcessingResult(
                        false,
                        message = "Invalid target face index."
                    )
                }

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

                current.recycle()
                working = next
            }

            val output = working
                ?: return ProcessingResult(
                    false,
                    message = "Face swap produced no output."
                )

            working = null

            return ProcessingResult(
                true,
                output,
                "Successfully swapped ${selectedIndices.size} face(s)."
            )

        } catch (e: OutOfMemoryError) {
            return ProcessingResult(
                false,
                message = "Not enough memory. Try smaller images."
            )
        } catch (e: Exception) {
            return ProcessingResult(
                false,
                message = "Face swap error: ${e.message ?: "Unknown error"}"
            )
        } finally {
            working?.recycle()
        }
    }

    fun clearVideoSource() {
        videoSourceEmbedding = null
    }

    private fun isReady(): Boolean {
        return modelsLoaded &&
            engine.isReady() &&
            engine.isEmapReady() &&
            detector.isLoaded() &&
            embedder.isLoaded()
    }

    @Synchronized
    override fun close() {
        modelsLoaded = false
        videoSourceEmbedding = null

        engine.close()
        detector.close()
        embedder.close()
    }
}
