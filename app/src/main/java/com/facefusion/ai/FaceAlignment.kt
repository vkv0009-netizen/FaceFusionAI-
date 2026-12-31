
package com.facefusion.ai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import kotlin.math.sqrt

object FaceAlignment {

    private val arcFaceTemplate = arrayOf(
        floatArrayOf(38.2946f, 51.6963f),
        floatArrayOf(73.5318f, 51.5014f),
        floatArrayOf(56.0252f, 71.7366f),
        floatArrayOf(41.5493f, 92.3655f),
        floatArrayOf(70.7299f, 92.2041f)
    )

    private fun template(size: Int): Array<FloatArray> {
        val scale = size / 112f
        val xOffset = if (size == 128) 8f else 0f

        return Array(5) { i ->
            floatArrayOf(
                arcFaceTemplate[i][0] * scale + xOffset,
                arcFaceTemplate[i][1] * scale
            )
        }
    }

    fun align(
        source: Bitmap,
        landmarks: List<FaceDetector.Point>,
        size: Int
    ): Bitmap {
        require(size == 112 || size == 128)
        require(landmarks.size == 5)

        val destination = template(size)
        val transform = estimateTransform(landmarks, destination)

        val output = Bitmap.createBitmap(
            size,
            size,
            Bitmap.Config.ARGB_8888
        )

        val inverse = Matrix()
        check(transform.invert(inverse)) {
            "Could not invert face alignment transform."
        }

        val canvas = Canvas(output)
        val paint = Paint(
            Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG
        )

        canvas.drawBitmap(source, inverse, paint)

        return output
    }

    private fun estimateTransform(
        sourcePoints: List<FaceDetector.Point>,
        targetPoints: Array<FloatArray>
    ): Matrix {
        val sourceCenterX =
            sourcePoints.map { it.x }.average().toFloat()
        val sourceCenterY =
            sourcePoints.map { it.y }.average().toFloat()

        val targetCenterX =
            targetPoints.map { it[0] }.average().toFloat()
        val targetCenterY =
            targetPoints.map { it[1] }.average().toFloat()

        var dot = 0.0
        var cross = 0.0
        var denominator = 0.0

        for (i in 0 until 5) {
            val sx = sourcePoints[i].x - sourceCenterX
            val sy = sourcePoints[i].y - sourceCenterY

            val tx = targetPoints[i][0] - targetCenterX
            val ty = targetPoints[i][1] - targetCenterY

            dot += sx * tx + sy * ty
            cross += sx * ty - sy * tx
            denominator += sx * sx + sy * sy
        }

        require(denominator > 0.0) {
            "Invalid facial landmarks."
        }

        val a = dot / denominator
        val b = cross / denominator

        val scale = sqrt(a * a + b * b).toFloat()
        val angle = Math.toDegrees(kotlin.math.atan2(b, a)).toFloat()

        val matrix = Matrix()
        matrix.setRotate(angle)
        matrix.postScale(scale, scale)

        val values = FloatArray(9)
        matrix.getValues(values)

        values[Matrix.MTRANS_X] =
            targetCenterX -
            values[Matrix.MSCALE_X] * sourceCenterX -
            values[Matrix.MSKEW_X] * sourceCenterY

        values[Matrix.MTRANS_Y] =
            targetCenterY -
            values[Matrix.MSKEW_Y] * sourceCenterX -
            values[Matrix.MSCALE_Y] * sourceCenterY

        matrix.setValues(values)

        return matrix
    }

    /**
     * Pastes the aligned swapped face into the original target.
     */
    fun pasteBack(
        original: Bitmap,
        swappedFace: Bitmap,
        targetLandmarks: List<FaceDetector.Point>
    ): Bitmap {
        require(swappedFace.width == 128)
        require(swappedFace.height == 128)
        require(targetLandmarks.size == 5)

        val forward = estimateTransform(
            targetLandmarks,
            template(128)
        )

        val inverse = Matrix()
        check(forward.invert(inverse)) {
            "Could not calculate inverse face transform."
        }

        val result = original.copy(
            Bitmap.Config.ARGB_8888,
            true
        )

        val canvas = Canvas(result)

        val faceLayer = Bitmap.createBitmap(
            original.width,
            original.height,
            Bitmap.Config.ARGB_8888
        )

        val faceCanvas = Canvas(faceLayer)
        val paint = Paint(
            Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG
        )

        faceCanvas.drawBitmap(
            swappedFace,
            inverse,
            paint
        )

        val mask = android.graphics.Path()
        val points = targetLandmarks

        val centerX = points.map { it.x }.average().toFloat()
        val centerY = points.map { it.y }.average().toFloat()

        val radiusX = points.maxOf { it.x } -
            points.minOf { it.x }

        val radiusY = points.maxOf { it.y } -
            points.minOf { it.y }

        val oval = RectF(
            centerX - radiusX * 0.95f,
            centerY - radiusY * 1.25f,
            centerX + radiusX * 0.95f,
            centerY + radiusY * 1.25f
        )

        mask.addOval(oval, android.graphics.Path.Direction.CW)

        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.FILL
        }

        val maskBitmap = Bitmap.createBitmap(
            original.width,
            original.height,
            Bitmap.Config.ALPHA_8
        )

        Canvas(maskBitmap).drawPath(mask, maskPaint)

        val maskedPaint = Paint(
            Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG
        ).apply {
            alpha = 245
            maskFilter = android.graphics.BlurMaskFilter(
                12f,
                android.graphics.BlurMaskFilter.Blur.NORMAL
            )
        }

        canvas.drawBitmap(
            faceLayer,
            0f,
            0f,
            maskedPaint
        )

        faceLayer.recycle()
        maskBitmap.recycle()

        return result
    }
}
