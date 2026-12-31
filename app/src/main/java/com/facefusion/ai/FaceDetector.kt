
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

class FaceDetector(context: Context) : AutoCloseable {

    private val environment = OrtEnvironment.getEnvironment()
    private val modelFile =
        File(context.filesDir, "models/det_10g.onnx")

    private var session: OrtSession? = null

    data class Face(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val score: Float,
        val landmarks: List<Point>
    )

    data class Point(
        val x: Float,
        val y: Float
    )

    private data class Detection(
        val face: Face
    )

    private val inputSize = 640
    private val strides = intArrayOf(8, 16, 32)
    private val scoreThreshold = 0.50f
    private val nmsThreshold = 0.40f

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

    fun detect(bitmap: Bitmap): List<Face> {
        val currentSession = session
            ?: throw IllegalStateException(
                "Face detector is not loaded. Call load() first."
            )

        val resized = Bitmap.createScaledBitmap(
            bitmap,
            inputSize,
            inputSize,
            true
        )

        val pixels = IntArray(inputSize * inputSize)
        resized.getPixels(
            pixels, 0, inputSize, 0, 0,
            inputSize, inputSize
        )

        val input = FloatArray(3 * inputSize * inputSize)

        for (y in 0 until inputSize) {
            for (x in 0 until inputSize) {
                val pixel = pixels[y * inputSize + x]
                val index = y * inputSize + x

                val r = (pixel shr 16) and 255
                val g = (pixel shr 8) and 255
                val b = pixel and 255

                input[index] = (r - 127.5f) / 128f
                input[inputSize * inputSize + index] =
                    (g - 127.5f) / 128f
                input[2 * inputSize * inputSize + index] =
                    (b - 127.5f) / 128f
            }
        }

        val tensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        )

        try {
            val inputName = currentSession.inputNames.first()

            currentSession.run(mapOf(inputName to tensor)).use { result ->

                val outputInfo = currentSession.outputInfo
                val outputNames = currentSession.outputNames.toList()

                val scoreOutputs = mutableMapOf<Int, String>()
                val boxOutputs = mutableMapOf<Int, String>()
                val landmarkOutputs = mutableMapOf<Int, String>()

                for (name in outputNames) {
                    val info = outputInfo[name]?.info as? TensorInfo
                        ?: continue

                    val shape = info.shape
                    if (shape.size < 2) continue

                    val count = shape[shape.size - 2].toInt()
                    val channels = shape.last().toInt()

                    when (channels) {
                        1 -> scoreOutputs[count] = name
                        4 -> boxOutputs[count] = name
                        10 -> landmarkOutputs[count] = name
                    }
                }

                val detections = mutableListOf<Detection>()

                for (stride in strides) {
                    val gridSize = inputSize / stride
                    val anchorCount = gridSize * gridSize * 2

                    val scoreName = scoreOutputs[anchorCount]
                        ?: continue

                    val boxName = boxOutputs[anchorCount]
                        ?: continue

                    val landmarkName = landmarkOutputs[anchorCount]
                        ?: continue

                    val scores = readOutput(result, scoreName)
                    val boxes = readOutput(result, boxName)
                    val landmarks = readOutput(result, landmarkName)

                    for (index in 0 until anchorCount) {
                        val score = scores[index]

                        if (score < scoreThreshold) continue

                        val anchorIndex = index / 2
                        val gridX = anchorIndex % gridSize
                        val gridY = anchorIndex / gridSize

                        val centerX = gridX * stride.toFloat()
                        val centerY = gridY * stride.toFloat()

                        val offset = index * 4

                        val left = centerX - boxes[offset] * stride
                        val top = centerY - boxes[offset + 1] * stride
                        val right = centerX + boxes[offset + 2] * stride
                        val bottom = centerY + boxes[offset + 3] * stride

                        val points = mutableListOf<Point>()

                        val landmarkOffset = index * 10

                        for (point in 0 until 5) {
                            val x = centerX +
                                landmarks[landmarkOffset + point * 2] * stride

                            val y = centerY +
                                landmarks[landmarkOffset + point * 2 + 1] * stride

                            points.add(Point(x, y))
                        }

                        detections.add(
                            Detection(
                                Face(
                                    left.coerceIn(0f, 640f),
                                    top.coerceIn(0f, 640f),
                                    right.coerceIn(0f, 640f),
                                    bottom.coerceIn(0f, 640f),
                                    score,
                                    points
                                )
                            )
                        )
                    }
                }

                val scaleX = bitmap.width / 640f
                val scaleY = bitmap.height / 640f

                return nonMaximumSuppression(
                    detections.map { detection ->
                        val face = detection.face

                        face.copy(
                            left = face.left * scaleX,
                            top = face.top * scaleY,
                            right = face.right * scaleX,
                            bottom = face.bottom * scaleY,
                            landmarks = face.landmarks.map {
                                Point(
                                    it.x * scaleX,
                                    it.y * scaleY
                                )
                            }
                        )
                    }
                )
            }
        } finally {
            tensor.close()
            if (resized !== bitmap) resized.recycle()
        }
    }

    private fun readOutput(
        result: OrtSession.Result,
        name: String
    ): FloatArray {
        val tensor = result.get(name).get() as OnnxTensor
        val buffer = tensor.floatBuffer
        buffer.rewind()

        val values = FloatArray(buffer.remaining())
        buffer.get(values)

        return values
    }

    private fun nonMaximumSuppression(
        faces: List<Face>
    ): List<Face> {
        val sorted = faces.sortedByDescending { it.score }
        val selected = mutableListOf<Face>()

        for (candidate in sorted) {
            var keep = true

            for (existing in selected) {
                if (intersectionOverUnion(candidate, existing) >
                    nmsThreshold
                ) {
                    keep = false
                    break
                }
            }

            if (keep) selected.add(candidate)
        }

        return selected
    }

    private fun intersectionOverUnion(
        a: Face,
        b: Face
    ): Float {
        val x1 = max(a.left, b.left)
        val y1 = max(a.top, b.top)
        val x2 = min(a.right, b.right)
        val y2 = min(a.bottom, b.bottom)

        val intersection =
            max(0f, x2 - x1) * max(0f, y2 - y1)

        val areaA =
            max(0f, a.right - a.left) *
            max(0f, a.bottom - a.top)

        val areaB =
            max(0f, b.right - b.left) *
            max(0f, b.bottom - b.top)

        val union = areaA + areaB - intersection

        return if (union <= 0f) 0f else intersection / union
    }

    override fun close() {
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
    }
}
