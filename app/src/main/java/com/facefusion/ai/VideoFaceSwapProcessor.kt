
package com.facefusion.ai

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Video face-swap export engine.
 *
 * Decodes source frames, applies the existing ONNX face-swap
 * processor, encodes MP4 video and copies the original audio track.
 */
class VideoFaceSwapProcessor(
    private val context: Context,
    private val faceProcessor: FaceSwapProcessor
) {

    data class ExportResult(
        val success: Boolean,
        val outputPath: String? = null,
        val message: String,
        val processedFrames: Int = 0
    )

    private val cancelled = AtomicBoolean(false)

    fun cancel() {
        cancelled.set(true)
    }

    fun process(
        videoUri: Uri,
        sourcePhoto: Bitmap,
        sourceFaceIndex: Int,
        trimStartPercent: Float = 0f,
        trimEndPercent: Float = 100f,
        onProgress: (Int) -> Unit = {}
    ): ExportResult {

        cancelled.set(false)

        var retriever: MediaMetadataRetriever? = null
        var extractor: MediaExtractor? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null

        var muxerStarted = false
        var videoTrackIndex = -1
        var audioTrackIndex = -1
        var processedFrames = 0

        try {
            val loaded = faceProcessor.load()

            if (!loaded.success) {
                return ExportResult(false, message = loaded.message)
            }

            val prepared = faceProcessor.prepareVideoSource(
                sourcePhoto,
                sourceFaceIndex
            )

            if (!prepared.success) {
                return ExportResult(false, message = prepared.message)
            }

            retriever = MediaMetadataRetriever()
            retriever.setDataSource(context, videoUri)

            val durationMs = retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_DURATION
            )?.toLongOrNull() ?: 0L

            if (durationMs <= 0L) {
                return ExportResult(
                    false,
                    message = "Could not determine video duration."
                )
            }

            val startMs = (
                durationMs * trimStartPercent.coerceIn(0f, 99f) / 100f
            ).toLong()

            val endMs = (
                durationMs * trimEndPercent.coerceIn(1f, 100f) / 100f
            ).toLong()

            if (endMs <= startMs) {
                return ExportResult(
                    false,
                    message = "Invalid video trim range."
                )
            }

            val firstFrame = retriever.getFrameAtTime(
                startMs * 1000L,
                MediaMetadataRetriever.OPTION_CLOSEST
            ) ?: return ExportResult(
                false,
                message = "Could not decode the first video frame."
            )

            val width = firstFrame.width and -2
            val height = firstFrame.height and -2

            if (width < 2 || height < 2) {
                firstFrame.recycle()
                return ExportResult(
                    false,
                    message = "Unsupported video dimensions."
                )
            }

            val outputDirectory = File(
                context.getExternalFilesDir(null) ?: context.filesDir,
                "FaceFusion"
            )

            if (!outputDirectory.exists()) {
                outputDirectory.mkdirs()
            }

            val outputFile = File(
                outputDirectory,
                "FaceFusion_Video_${System.currentTimeMillis()}.mp4"
            )

            val frameRate = 15
            val frameDurationUs = 1_000_000L / frameRate
            val bitRate = max(4_000_000, width * height * 5)

            val format = MediaFormat.createVideoFormat(
                MediaFormat.MIMETYPE_VIDEO_AVC,
                width,
                height
            ).apply {
                setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfoColor.FORMAT_YUV420_SEMIPLANAR
                )
                setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
                setInteger(MediaFormat.KEY_FRAME_RATE, frameRate)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }

            encoder = MediaCodec.createEncoderByType(
                MediaFormat.MIMETYPE_VIDEO_AVC
            )

            encoder.configure(
                format,
                null,
                null,
                MediaCodec.CONFIGURE_FLAG_ENCODE
            )

            encoder.start()

            muxer = MediaMuxer(
                outputFile.absolutePath,
                MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4
            )

            extractor = MediaExtractor()
            extractor.setDataSource(context, videoUri, null)

            var audioSourceTrack = -1
            var audioFormat: MediaFormat? = null

            for (i in 0 until extractor.trackCount) {
                val trackFormat = extractor.getTrackFormat(i)
                val mime = trackFormat.getString(
                    MediaFormat.KEY_MIME
                ) ?: continue

                if (mime.startsWith("audio/")) {
                    audioSourceTrack = i
                    audioFormat = trackFormat
                    break
                }
            }

            val audioExtractor = extractor
            val audioTrackFormat = audioFormat

            if (audioSourceTrack >= 0 && audioTrackFormat != null) {
                audioTrackIndex = muxer.addTrack(audioTrackFormat)
            }

            val bufferInfo = MediaCodec.BufferInfo()

            var encoderFinished = false
            var frameIndex = 0L

            val totalFrames = max(
                1L,
                ((endMs - startMs) * frameRate / 1000L)
            )

            while (!encoderFinished) {

                if (cancelled.get()) {
                    throw InterruptedException("Video processing cancelled.")
                }

                val inputIndex = encoder.dequeueInputBuffer(10_000)

                if (inputIndex >= 0) {
                    val inputBuffer = encoder.getInputBuffer(inputIndex)
                        ?: throw IllegalStateException(
                            "Encoder input buffer unavailable."
                        )

                    inputBuffer.clear()

                    val timestampUs = frameIndex * frameDurationUs
                    val sourceTimeMs = startMs +
                        timestampUs / 1000L

                    if (
                        sourceTimeMs >= endMs ||
                        frameIndex >= totalFrames
                    ) {
                        encoder.queueInputBuffer(
                            inputIndex,
                            0,
                            0,
                            timestampUs,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                    } else {

                        val frame = if (frameIndex == 0L) {
                            firstFrame
                        } else {
                            retriever.getFrameAtTime(
                                sourceTimeMs * 1000L,
                                MediaMetadataRetriever.OPTION_CLOSEST
                            )
                        }

                        if (frame == null) {
                            encoder.queueInputBuffer(
                                inputIndex,
                                0,
                                0,
                                timestampUs,
                                0
                            )
                        } else {
                            val scaled = if (
                                frame.width != width ||
                                frame.height != height
                            ) {
                                Bitmap.createScaledBitmap(
                                    frame,
                                    width,
                                    height,
                                    true
                                )
                            } else {
                                frame
                            }

                            val swapped = faceProcessor.processVideoFrame(
                                scaled
                            )

                            if (!swapped.success) {
                                if (scaled !== frame) scaled.recycle()
                                if (frame !== firstFrame) frame.recycle()

                                throw IllegalStateException(
                                    swapped.message
                                )
                            }

                            val outputBitmap = swapped.bitmap
                                ?: throw IllegalStateException(
                                    "Frame processor returned no bitmap."
                                )

                            val yuv = bitmapToNv12(
                                outputBitmap,
                                width,
                                height
                            )

                            if (yuv.size > inputBuffer.remaining()) {
                                outputBitmap.recycle()
                                if (scaled !== frame) scaled.recycle()
                                if (frame !== firstFrame) frame.recycle()

                                throw IllegalStateException(
                                    "Video encoder input buffer is too small."
                                )
                            }

                            inputBuffer.put(yuv)

                            encoder.queueInputBuffer(
                                inputIndex,
                                0,
                                yuv.size,
                                timestampUs,
                                0
                            )

                            outputBitmap.recycle()

                            if (scaled !== frame) scaled.recycle()
                            if (frame !== firstFrame) frame.recycle()

                            processedFrames++
                            onProgress(
                                ((processedFrames * 100L) /
                                    totalFrames).toInt().coerceIn(0, 99)
                            )
                        }
                    }

                    frameIndex++
                }

                while (true) {
                    val outputIndex = encoder.dequeueOutputBuffer(
                        bufferInfo,
                        0
                    )

                    when {
                        outputIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            break
                        }

                        outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            if (muxerStarted) {
                                throw IllegalStateException(
                                    "Encoder output format changed unexpectedly."
                                )
                            }

                            videoTrackIndex = muxer.addTrack(
                                encoder.outputFormat
                            )

                            muxer.start()
                            muxerStarted = true
                        }

                        outputIndex >= 0 -> {
                            val outputBuffer = encoder.getOutputBuffer(
                                outputIndex
                            )

                            if (
                                bufferInfo.flags and
                                MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                            ) {
                                bufferInfo.size = 0
                            }

                            if (
                                bufferInfo.size > 0 &&
                                outputBuffer != null &&
                                muxerStarted
                            ) {
                                outputBuffer.position(
                                    bufferInfo.offset
                                )
                                outputBuffer.limit(
                                    bufferInfo.offset + bufferInfo.size
                                )

                                muxer.writeSampleData(
                                    videoTrackIndex,
                                    outputBuffer,
                                    bufferInfo
                                )
                            }

                            encoderFinished =
                                bufferInfo.flags and
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0

                            encoder.releaseOutputBuffer(
                                outputIndex,
                                false
                            )
                        }
                    }
                }
            }

            firstFrame.recycle()

            if (!muxerStarted) {
                throw IllegalStateException(
                    "Video encoder did not produce an output format."
                )
            }

            // Copy the original audio samples into the exported MP4.
            if (audioSourceTrack >= 0 && audioTrackIndex >= 0) {
                audioExtractor.selectTrack(audioSourceTrack)

                audioExtractor.seekTo(
                    startMs * 1000L,
                    MediaExtractor.SEEK_TO_CLOSEST_SYNC
                )

                val audioBuffer = ByteBuffer.allocate(
                    1024 * 1024
                )

                val audioInfo = MediaCodec.BufferInfo()

                while (true) {
                    if (cancelled.get()) {
                        throw InterruptedException(
                            "Video processing cancelled."
                        )
                    }

                    audioBuffer.clear()

                    val sampleTime = audioExtractor.sampleTime

                    if (
                        sampleTime < 0L ||
                        sampleTime >= endMs * 1000L
                    ) {
                        break
                    }

                    val size = audioExtractor.readSampleData(
                        audioBuffer,
                        0
                    )

                    if (size < 0) break

                    audioInfo.set(
                        0,
                        size,
                        max(0L, sampleTime - startMs * 1000L),
                        audioExtractor.sampleFlags
                    )

                    muxer.writeSampleData(
                        audioTrackIndex,
                        audioBuffer,
                        audioInfo
                    )

                    if (!audioExtractor.advance()) break
                }
            }

            onProgress(100)

            return ExportResult(
                true,
                outputFile.absolutePath,
                "Video export completed.",
                processedFrames
            )

        } catch (e: InterruptedException) {
            return ExportResult(
                false,
                message = e.message ?: "Processing cancelled.",
                processedFrames = processedFrames
            )

        } catch (e: Exception) {
            return ExportResult(
                false,
                message = "Video export failed: ${
                    e.message ?: e.javaClass.simpleName
                }",
                processedFrames = processedFrames
            )

        } finally {
            try {
                retriever?.release()
            } catch (_: Exception) {
            }

            try {
                extractor?.release()
            } catch (_: Exception) {
            }

            try {
                encoder?.stop()
            } catch (_: Exception) {
            }

            try {
                encoder?.release()
            } catch (_: Exception) {
            }

            try {
                if (muxerStarted) muxer?.stop()
            } catch (_: Exception) {
            }

            try {
                muxer?.release()
            } catch (_: Exception) {
            }

            faceProcessor.clearVideoSource()
        }
    }

    /**
     * Converts ARGB pixels into NV12 YUV420 semi-planar data.
     */
    private fun bitmapToNv12(
        bitmap: Bitmap,
        width: Int,
        height: Int
    ): ByteArray {

        val pixels = IntArray(width * height)

        bitmap.getPixels(
            pixels,
            0,
            width,
            0,
            0,
            width,
            height
        )

        val frameSize = width * height
        val output = ByteArray(frameSize + frameSize / 2)

        var yIndex = 0
        var uvIndex = frameSize

        for (row in 0 until height) {
            for (col in 0 until width) {
                val pixel = pixels[row * width + col]

                val r = (pixel shr 16) and 255
                val g = (pixel shr 8) and 255
                val b = pixel and 255

                val y = (
                    16 + 0.257 * r +
                        0.504 * g +
                        0.098 * b
                    ).toInt().coerceIn(16, 235)

                output[yIndex++] = y.toByte()

                if (row % 2 == 0 && col % 2 == 0) {
                    val u = (
                        128 - 0.148 * r -
                            0.291 * g +
                            0.439 * b
                        ).toInt().coerceIn(16, 240)

                    val v = (
                        128 + 0.439 * r -
                            0.368 * g -
                            0.071 * b
                        ).toInt().coerceIn(16, 240)

                    output[uvIndex++] = u.toByte()
                    output[uvIndex++] = v.toByte()
                }
            }
        }

        return output
    }

    private object MediaCodecInfoColor {
        const val FORMAT_YUV420_SEMIPLANAR = 21
    }
}
