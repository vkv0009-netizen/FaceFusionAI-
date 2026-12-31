
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.sqrt

class FaceSwapEngine(context: Context) : AutoCloseable {

    private val modelDirectory = File(context.filesDir, "models")
    private val environment = OrtEnvironment.getEnvironment()
    private val sessions = mutableMapOf<String, OrtSession>()

    private var emap: FloatArray? = null

    data class ModelStatus(
        val name: String,
        val loaded: Boolean,
        val inputs: List<String> = emptyList(),
        val outputs: List<String> = emptyList(),
        val error: String? = null
    )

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

        val requiredModels = listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        )

        val statuses = requiredModels.map { name ->
            val file = File(modelDirectory, name)

            if (!file.exists() || file.length() == 0L) {
                return@map ModelStatus(
                    name,
                    false,
                    error = "Model missing or empty"
                )
            }

            try {
                val options = OrtSession.SessionOptions()
                val session = try {
                    environment.createSession(file.absolutePath, options)
                } finally {
                    options.close()
                }

                sessions[name] = session

                ModelStatus(
                    name,
                    true,
                    describeNodes(session.inputInfo),
                    describeNodes(session.outputInfo)
                )
            } catch (e: Exception) {
                ModelStatus(
                    name,
                    false,
                    error = e.message ?: "ONNX loading failed"
                )
            }
        }

        val emapFile = File(modelDirectory, "emap.bin")
        if (emapFile.exists()) {
            try {
                emap = loadEmap(emapFile)
            } catch (e: Exception) {
                emap = null
            }
        }

        return statuses
    }

    private fun loadEmap(file: File): FloatArray {
        val bytes = file.readBytes()
        require(bytes.size == 8 + 512 * 512 * 4) {
            "Invalid emap.bin size. Expected 1,048,584 bytes."
        }

        val buffer = ByteBuffer.wrap(bytes)
            .order(ByteOrder.LITTLE_ENDIAN)

        val rows = buffer.int
        val columns = buffer.int

        require(rows == 512 && columns == 512) {
            "Invalid EMAP dimensions: ${rows}x$columns"
        }

        val matrix = FloatArray(512 * 512)
        for (i in matrix.indices) {
            matrix[i] = buffer.float
        }

        return matrix
    }

    fun isReady(): Boolean {
        return listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        ).all { sessions.containsKey(it) }
    }

    fun isEmapReady(): Boolean = emap != null

    /**
     * Converts a normalized 512-dimensional ArcFace embedding
     * using the real 512x512 INSwapper EMAP matrix.
     */
    fun transformEmbedding(embedding: FloatArray): FloatArray {
        require(embedding.size == 512) {
            "Source embedding must contain 512 values."
        }

        val matrix = emap
            ?: throw IllegalStateException(
                "emap.bin is missing or invalid."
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
        require(length > 0f) {
            "Invalid transformed face embedding."
        }

        for (i in output.indices) {
            output[i] /= length
        }

        return output
    }

    /**
     * Runs INSwapper on an already aligned 128x128 target face.
     *
     * sourceEmbedding must be a 512-value ArcFace embedding
     * generated from an already aligned 112x112 source face.
     *
     * Face detection, alignment and final image blending are
     * separate pipeline stages.
     */
    fun swapAlignedFace(
        targetAligned: Bitmap,
        sourceEmbedding: FloatArray
    ): Bitmap {
        require(targetAligned.width == 128 &&
                targetAligned.height == 128) {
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

        for (y in 0 until 128) {
            for (x in 0 until 128) {
                val pixel = pixels[y * 128 + x]
                val index = y * 128 + x

                imageInput[index] =
                    ((pixel shr 16) and 0xFF) / 255f

                imageInput[128 * 128 + index] =
                    ((pixel shr 8) and 0xFF) / 255f

                imageInput[2 * 128 * 128 + index] =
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
                    shape?.contentEquals(longArrayOf(1, 3, 128, 128)) == true
                }?.key ?: throw IllegalStateException(
                    "Could not identify INSwapper image input."
                )

            val embeddingInputName = session.inputInfo.entries
                .firstOrNull {
                    val shape = (it.value.info as? TensorInfo)?.shape
                    shape?.contentEquals(longArrayOf(1, 512)) == true
                }?.key ?: throw IllegalStateException(
                    "Could not identify INSwapper embedding input."
                )

            val inputs = mapOf(
                imageInputName to imageTensor,
                embeddingInputName to embeddingTensor
            )

            session.run(inputs).use { result ->
                val outputName = session.outputInfo.keys.first()
                val outputTensor = result.get(outputName).get() as OnnxTensor
                val outputBuffer = outputTensor.floatBuffer
                outputBuffer.rewind()

                val outputBitmap = Bitmap.createBitmap(
                    128, 128, Bitmap.Config.ARGB_8888
                )

                val outputPixels = IntArray(128 * 128)

                for (i in outputPixels.indices) {
                    val r = (outputBuffer.get() * 255f)
                        .toInt().coerceIn(0, 255)
                    val g = (outputBuffer.get() * 255f)
                        .toInt().coerceIn(0, 255)
                    val b = (outputBuffer.get() * 255f)
                        .toInt().coerceIn(0, 255)

                    outputPixels[i] =
                        (0xFF shl 24) or
                        (r shl 16) or
                        (g shl 8) or b
                }

                outputBitmap.setPixels(
                    outputPixels, 0, 128, 0, 0, 128, 128
                )

                return outputBitmap
            }
        } finally {
            imageTensor.close()
            embeddingTensor.close()
        }
    }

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
