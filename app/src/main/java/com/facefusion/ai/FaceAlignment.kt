
package com.facefusion.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.sqrt

object FaceAlignment {

    private const val LANDMARK_COUNT = 5

    private val arcFaceTemplate = arrayOf(
        floatArrayOf(38.2946f, 51.6963f),
        floatArrayOf(73.5318f, 51.5014f),
        floatArrayOf(56.0252f, 71.7366f),
        floatArrayOf(41.5493f, 92.3655f),
        floatArrayOf(70.7299f, 92.2041f)
    )

    private fun template(size: Int): Array<FloatArray> {
        val scale = size / 112f

        return Array(LANDMARK_COUNT) { i ->
            floatArrayOf(
                arcFaceTemplate[i][0] * scale,
                arcFaceTemplate[i][1] * scale
            )
        }
    }

    fun align(
        source: Bitmap,
        landmarks: List<FaceDetector.Point>,
        size: Int
    ): Bitmap {

        require(size > 0) {
            "Invalid alignment size."
        }

        require(landmarks.size == LANDMARK_COUNT) {
            "Exactly five facial landmarks are required."
        }

        val destination = template(size)
        val transform = estimateTransform(
            landmarks,
            destination
        )

        val output = Bitmap.createBitmap(
            size,
            size,
            Bitmap.Config.ARGB_8888
        )

        val canvas = Canvas(output)

        val paint = Paint(
            Paint.ANTI_ALIAS_FLAG or
                Paint.FILTER_BITMAP_FLAG
        )

        canvas.drawBitmap(source, transform, paint)

        return output
    }

    /**
     * Pastes the swapped face back into the original.
     * The target mouth is preserved using the two mouth
     * corner landmarks, with a feathered transition.
     */
    fun pasteBack(
        original: Bitmap,
        swappedFace: Bitmap,
        targetLandmarks: List<FaceDetector.Point>
    ): Bitmap {

        require(targetLandmarks.size == LANDMARK_COUNT) {
            "Exactly five target landmarks are required."
        }

        require(
            swappedFace.width == 128 &&
            swappedFace.height == 128
        ) {
            "Swapped face must be 128x128."
        }

        val output = original.copy(
            Bitmap.Config.ARGB_8888,
            true
        )

        val maskedFace = createFeatheredFace(
            swappedFace,
            preserveMouth = true
        )

        try {
            val destination = template(128)

            val transform = estimateTransform(
                destination,
                targetLandmarks
            )

            val canvas = Canvas(output)

            val paint = Paint(
                Paint.ANTI_ALIAS_FLAG or
                    Paint.FILTER_BITMAP_FLAG
            )

            canvas.drawBitmap(
                maskedFace,
                transform,
                paint
            )

        } catch (e: Exception) {
            output.recycle()
            throw e
        } finally {
            maskedFace.recycle()
        }

        return output
    }

    /**
     * Creates a feathered face mask.
     *
     * When preserveMouth is enabled, the central mouth
     * region remains transparent so the original target
     * mouth is visible underneath the swapped face.
     */
    private fun createFeatheredFace(
        source: Bitmap,
        preserveMouth: Boolean
    ): Bitmap {

        val width = source.width
        val height = source.height

        val pixels = IntArray(width * height)

        source.getPixels(
            pixels,
            0,
            width,
            0,
            0,
            width,
            height
        )

        val centerX = width / 2f
        val centerY = height * 0.51f

        val radiusX = width * 0.49f
        val radiusY = height * 0.53f

        // ArcFace template mouth-corner positions scaled to 128.
        val mouthLeftX = 41.5493f * (128f / 112f)
        val mouthLeftY = 92.3655f * (128f / 112f)

        val mouthRightX = 70.7299f * (128f / 112f)
        val mouthRightY = 92.2041f * (128f / 112f)

        val mouthCenterX = (mouthLeftX + mouthRightX) / 2f
        val mouthCenterY = (mouthLeftY + mouthRightY) / 2f

        val mouthHalfWidth =
            kotlin.math.abs(mouthRightX - mouthLeftX) / 2f

        val mouthRadiusX = mouthHalfWidth * 1.12f
        val mouthRadiusY = mouthHalfWidth * 0.72f

        for (y in 0 until height) {
            for (x in 0 until width) {

                val index = y * width + x

                val dx = (x - centerX) / radiusX
                val dy = (y - centerY) / radiusY

                val distance = sqrt(
                    dx * dx + dy * dy
                )

                val faceAlpha = when {
                    distance <= 0.72f -> 1f
                    distance >= 1f -> 0f
                    else -> {
                        val t = (distance - 0.72f) / 0.28f
                        val smooth = t * t * (3f - 2f * t)
                        1f - smooth
                    }
                }

                var alphaFactor = faceAlpha

                if (preserveMouth) {

                    val mouthDx =
                        (x - mouthCenterX) / mouthRadiusX

                    val mouthDy =
                        (y - mouthCenterY) / mouthRadiusY

                    val mouthDistance = sqrt(
                        mouthDx * mouthDx +
                            mouthDy * mouthDy
                    )

                    // Transparent over the target mouth.
                    // Feather the boundary to reduce visible seams.
                    val mouthAlpha = when {
                        mouthDistance <= 0.90f -> 0f
                        mouthDistance >= 1.45f -> 1f
                        else -> {
                            val t =
                                (mouthDistance - 0.90f) / 0.55f

                            t * t * (3f - 2f * t)
                        }
                    }

                    alphaFactor *= mouthAlpha
                }

                val pixel = pixels[index]
                val originalAlpha =
                    (pixel ushr 24) and 0xFF

                val newAlpha = (
                    originalAlpha * alphaFactor
                ).toInt().coerceIn(0, 255)

                pixels[index] =
                    (pixel and 0x00FFFFFF) or
                        (newAlpha shl 24)
            }
        }

        val result = Bitmap.createBitmap(
            width,
            height,
            Bitmap.Config.ARGB_8888
        )

        result.setPixels(
            pixels,
            0,
            width,
            0,
            0,
            width,
            height
        )

        return result
    }

    private fun estimateTransform(
        sourcePoints: List<FaceDetector.Point>,
        destinationPoints: Array<FloatArray>
    ): Matrix {

        require(sourcePoints.size == LANDMARK_COUNT)
        require(destinationPoints.size == LANDMARK_COUNT)

        val source = Array(LANDMARK_COUNT) { i ->
            floatArrayOf(
                sourcePoints[i].x,
                sourcePoints[i].y
            )
        }

        return calculateMatrix(
            source,
            destinationPoints
        )
    }

    private fun estimateTransform(
        sourcePoints: Array<FloatArray>,
        destinationPoints: List<FaceDetector.Point>
    ): Matrix {

        require(sourcePoints.size == LANDMARK_COUNT)
        require(destinationPoints.size == LANDMARK_COUNT)

        val destination = Array(LANDMARK_COUNT) { i ->
            floatArrayOf(
                destinationPoints[i].x,
                destinationPoints[i].y
            )
        }

        return calculateMatrix(
            sourcePoints,
            destination
        )
    }

    private fun calculateMatrix(
        source: Array<FloatArray>,
        destination: Array<FloatArray>
    ): Matrix {

        var sourceMeanX = 0f
        var sourceMeanY = 0f
        var destinationMeanX = 0f
        var destinationMeanY = 0f

        for (i in 0 until LANDMARK_COUNT) {
            sourceMeanX += source[i][0]
            sourceMeanY += source[i][1]

            destinationMeanX += destination[i][0]
            destinationMeanY += destination[i][1]
        }

        sourceMeanX /= LANDMARK_COUNT
        sourceMeanY /= LANDMARK_COUNT

        destinationMeanX /= LANDMARK_COUNT
        destinationMeanY /= LANDMARK_COUNT

        var numeratorA = 0.0
        var numeratorB = 0.0
        var denominator = 0.0

        for (i in 0 until LANDMARK_COUNT) {

            val x = source[i][0] - sourceMeanX
            val y = source[i][1] - sourceMeanY

            val u = destination[i][0] - destinationMeanX
            val v = destination[i][1] - destinationMeanY

            numeratorA += x * u + y * v
            numeratorB += x * v - y * u

            denominator += x * x + y * y
        }

        require(denominator > 0.000001) {
            "Invalid facial landmarks."
        }

        val a = (numeratorA / denominator).toFloat()
        val b = (numeratorB / denominator).toFloat()

        val translateX =
            destinationMeanX -
                (a * sourceMeanX - b * sourceMeanY)

        val translateY =
            destinationMeanY -
                (b * sourceMeanX + a * sourceMeanY)

        val matrix = Matrix()

        matrix.setValues(
            floatArrayOf(
                a, -b, translateX,
                b, a, translateY,
                0f, 0f, 1f
            )
        )

        return matrix
    }
}
