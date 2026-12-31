
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.sqrt

class FaceEmbedder(context: Context) : AutoCloseable {

    private val environment = OrtEnvironment.getEnvironment()

    private val modelFile = File(
        context.filesDir,
        "models/w600k_r50.onnx"
    )

    private var session: OrtSession? = null

    fun load(): Boolean {
        close()

        if (!modelFile.exists() || modelFile.length() == 0L) {
            return false
        }

        return try {
            val options = OrtSession.SessionOptions()

            try {
                session = environment.createSession(
                    modelFile.absolutePath,
                    options
                )
            } finally {
                options.close()
            }

            true
        } catch (_: Exception) {
            false
        }
    }

    fun isLoaded(): Boolean = session != null

    /**
     * Generates an L2-normalized 512-dimensional ArcFace embedding.
     *
     * Input must be an aligned 112x112 RGB face.
     */
    fun getEmbedding(alignedFace: Bitmap): FloatArray {
        require(
            alignedFace.width == 112 &&
            alignedFace.height == 112
        ) {
            "ArcFace input must be 112x112."
        }

        val currentSession = session
            ?: throw IllegalStateException(
                "Face embedding model is not loaded."
            )

        val pixels = IntArray(112 * 112)

        alignedFace.getPixels(
            pixels,
            0,
            112,
            0,
            0,
            112,
            112
        )

        val input = FloatArray(3 * 112 * 112)

        for (y in 0 until 112) {
            for (x in 0 until 112) {
                val pixel = pixels[y * 112 + x]
                val index = y * 112 + x

                val red = (pixel shr 16) and 255
                val green = (pixel shr 8) and 255
                val blue = pixel and 255

                input[index] =
                    (red - 127.5f) / 127.5f

                input[112 * 112 + index] =
                    (green - 127.5f) / 127.5f

                input[2 * 112 * 112 + index] =
                    (blue - 127.5f) / 127.5f
            }
        }

        val tensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, 112, 112)
        )

        try {
            val inputName =
                currentSession.inputNames.first()

            currentSession.run(
                mapOf(inputName to tensor)
            ).use { result ->

                val outputName =
                    currentSession.outputNames.first()

                val outputTensor =
                    result.get(outputName).get() as OnnxTensor

                val buffer = outputTensor.floatBuffer
                buffer.rewind()

                require(buffer.remaining() == 512) {
                    "Unexpected ArcFace output size: " +
                    "${buffer.remaining()}. Expected 512."
                }

                val embedding = FloatArray(512)
                buffer.get(embedding)

                return normalize(embedding)
            }
        } finally {
            tensor.close()
        }
    }

    private fun normalize(values: FloatArray): FloatArray {
        var sum = 0.0

        for (value in values) {
            sum += value.toDouble() * value.toDouble()
        }

        val norm = sqrt(sum).toFloat()

        require(norm > 0f) {
            "Invalid face embedding."
        }

        return FloatArray(values.size) { index ->
            values[index] / norm
        }
    }

    override fun close() {
        try {
            session?.close()
        } catch (_: Exception) {
        }

        session = null
    }
}
