
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

class FaceSwapEngine(context: Context) : AutoCloseable {

    private val modelDirectory = File(context.filesDir, "models")
    private val environment = OrtEnvironment.getEnvironment()
    private val sessions = mutableMapOf<String, OrtSession>()

    private var emap: FloatArray? = null
    private var emapError: String? = null

    data class ModelStatus(
        val name: String,
        val loaded: Boolean,
        val inputs: List<String> = emptyList(),
        val outputs: List<String> = emptyList(),
        val error: String? = null
    )

    fun getEmapError(): String {
        return emapError ?: "No EMAP extraction error recorded."
    }

    private fun describeNodes(
        nodes: Map<String, ai.onnxruntime.NodeInfo>
    ): List<String> {
        return nodes.map { (name, node) ->
            val info = node.info
            if (info is TensorInfo) {
                "$name | Shape: ${info.shape.contentToString()} | Type: ${info.type}"
            } else {
                "$name | ${info.javaClass.simpleName}"
            }
        }
    }

    @Synchronized
    fun loadModels(): List<ModelStatus> {
        close()

        if (!modelDirectory.exists()) {
            modelDirectory.mkdirs()
        }

        val requiredModels = listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        )

        val statuses = requiredModels.map { name ->
            val file = File(modelDirectory, name)

            if (!file.exists() || file.length() == 0L) {
                return@map ModelStatus(
                    name = name,
                    loaded = false,
                    error = "Model missing or empty: ${file.name}"
                )
            }

            try {
                val options = OrtSession.SessionOptions()

                val session = try {
                    environment.createSession(
                        file.absolutePath,
                        options
                    )
                } finally {
                    options.close()
                }

                sessions[name] = session

                ModelStatus(
                    name = name,
                    loaded = true,
                    inputs = describeNodes(session.inputInfo),
                    outputs = describeNodes(session.outputInfo)
                )

            } catch (e: Exception) {
                ModelStatus(
                    name = name,
                    loaded = false,
                    error = e.message ?: "ONNX loading failed"
                )
            }
        }

        val inswapperFile = File(
            modelDirectory,
            "inswapper_128.onnx"
        )

        try {
            check(inswapperFile.exists()) {
                "inswapper_128.onnx is missing"
            }

            check(inswapperFile.length() > 0L) {
                "inswapper_128.onnx is empty"
            }

            val extracted = OnnxEmapExtractor.extract(inswapperFile)

            check(extracted.size == 512 * 512) {
                "Invalid EMAP size: ${extracted.size}"
            }

            check(extracted.all { it.isFinite() }) {
                "EMAP contains invalid values."
            }

            check(extracted.any { it != 0f }) {
                "EMAP matrix contains only zero values."
            }

            emap = extracted
            emapError = null

        } catch (e: Exception) {
            emap = null
            emapError = "${e.javaClass.simpleName}: ${e.message ?: "Unknown extraction error"}"
        }

        return statuses
    }

    fun isReady(): Boolean {
        return listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        ).all { sessions.containsKey(it) }
    }

    fun isEmapReady(): Boolean {
        return emap != null
    }

    fun transformEmbedding(embedding: FloatArray): FloatArray {
        require(embedding.size == 512) {
            "Source embedding must contain 512 values."
        }

        val matrix = emap
            ?: throw IllegalStateException(
                "EMAP extraction failed: ${getEmapError()}"
            )

        val output = FloatArray(512)

        for (column in 0 until 512) {
            var sum = 0f

            for (row in 0 until 512) {
                sum += embedding[row] * matrix[row * 512 + column]
            }

            output[column] = sum
        }

        var norm = 0.0

        for (value in output) {
            norm += value.toDouble() * value.toDouble()
        }

        val length = sqrt(norm).toFloat()

        require(length > 0f && length.isFinite()) {
            "Invalid transformed face embedding."
        }

        for (i in output.indices) {
            output[i] /= length
        }

        return output
    }

    fun swapAlignedFace(
        targetAligned: Bitmap,
        sourceEmbedding: FloatArray
    ): Bitmap {

        require(
            targetAligned.width == 128 &&
            targetAligned.height == 128
        ) {
            "Target face must be aligned to 128x128."
        }

        val session = sessions["inswapper_128.onnx"]
            ?: throw IllegalStateException(
                "INSwapper model is not loaded."
            )

        val latent = transformEmbedding(sourceEmbedding)

        val imageInput = FloatArray(3 * 128 * 128)
        val pixels = IntArray(128 * 128)

        targetAligned.getPixels(
            pixels, 0, 128, 0, 0, 128, 128
        )

        val planeSize = 128 * 128

        for (y in 0 until 128) {
            for (x in 0 until 128) {
                val pixel = pixels[y * 128 + x]
                val index = y * 128 + x

                imageInput[index] =
                    ((pixel shr 16) and 0xFF) / 255f

                imageInput[planeSize + index] =
                    ((pixel shr 8) and 0xFF) / 255f

                imageInput[2 * planeSize + index] =
                    (pixel and 0xFF) / 255f
            }
        }

        val imageTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(imageInput),
            longArrayOf(1, 3, 128, 128)
        )

        val embeddingTensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(latent),
            longArrayOf(1, 512)
        )

        try {
            val imageInputName = session.inputInfo.entries
                .firstOrNull {
                    val shape = (it.value.info as? TensorInfo)?.shape
                    shape?.contentEquals(
                        longArrayOf(1, 3, 128, 128)
                    ) == true
                }?.key ?: error(
                    "Could not identify INSwapper image input."
                )

            val embeddingInputName = session.inputInfo.entries
                .firstOrNull {
                    val shape = (it.value.info as? TensorInfo)?.shape
                    shape?.contentEquals(
                        longArrayOf(1, 512)
                    ) == true
                }?.key ?: error(
                    "Could not identify INSwapper embedding input."
                )

            val inputs = mapOf(
                imageInputName to imageTensor,
                embeddingInputName to embeddingTensor
            )

            session.run(inputs).use { result ->

                val outputName = session.outputInfo.keys.first()

                val outputTensor =
                    result.get(outputName).get() as OnnxTensor

                val outputInfo =
                    session.outputInfo[outputName]?.info as? TensorInfo
                        ?: error("Invalid INSwapper output tensor.")

                val shape = outputInfo.shape

                require(
                    shape.contentEquals(longArrayOf(1, 3, 128, 128))
                ) {
                    "Unexpected output shape: ${shape.contentToString()}"
                }

                val buffer = outputTensor.floatBuffer
                buffer.rewind()

                require(buffer.remaining() >= 3 * planeSize) {
                    "INSwapper output tensor is incomplete."
                }

                val outputPixels = IntArray(planeSize)

                for (i in 0 until planeSize) {
                    val r = (buffer.get(i) * 255f)
                        .toInt().coerceIn(0, 255)

                    val g = (buffer.get(planeSize + i) * 255f)
                        .toInt().coerceIn(0, 255)

                    val b = (buffer.get(2 * planeSize + i) * 255f)
                        .toInt().coerceIn(0, 255)

                    outputPixels[i] =
                        (0xFF shl 24) or
                        (r shl 16) or
                        (g shl 8) or b
                }

                val outputBitmap = Bitmap.createBitmap(
                    128,
                    128,
                    Bitmap.Config.ARGB_8888
                )

                outputBitmap.setPixels(
                    outputPixels,
                    0,
                    128,
                    0,
                    0,
                    128,
                    128
                )

                return outputBitmap
            }

        } finally {
            imageTensor.close()
            embeddingTensor.close()
        }
    }

    @Synchronized
    override fun close() {
        sessions.values.forEach {
            try {
                it.close()
            } catch (_: Exception) {
            }
        }

        sessions.clear()
        emap = null
    }
}
