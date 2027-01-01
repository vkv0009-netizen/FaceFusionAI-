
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
        var firstFrame: Bitmap? = null

        var muxerStarted = false
        var videoTrackIndex = -1
        var audioTrackIndex = -1
        var processedFrames = 0

        return try {
    require(
                trimStartPercent in 0f..100f &&
                trimEndPercent in 0f..100f &&
                trimStartPercent < trimEndPercent
            ) {
                "Invalid video trim range."
            }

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
                durationMs * trimStartPercent / 100f
            ).toLong()

            val endMs = (
                durationMs * trimEndPercent / 100f
            ).toLong()

            if (endMs <= startMs) {
                return ExportResult(
                    false,
                    message = "Invalid video trim range."
                )
            }

            firstFrame = retriever.getFrameAtTime(
                startMs * 1000L,
                MediaMetadataRetriever.OPTION_CLOSEST
            ) ?: return ExportResult(
                false,
                message = "Could not decode the first video frame."
            )

            val width = firstFrame!!.width and -2
            val height = firstFrame!!.height and -2

            if (width < 2 || height < 2) {
                return ExportResult(
                    false,
                    message = "Unsupported video dimensions."
                )
            }

            val outputDirectory = File(
                context.getExternalFilesDir(null) ?: context.filesDir,
                "FaceFusion"
            )

            if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
                return ExportResult(
                    false,
                    message = "Could not create output folder."
                )
            }

            val outputFile = File(
                outputDirectory,
                "FaceFusion_Video_${System.currentTimeMillis()}.mp4"
            )

            // Read the source frame-rate metadata and use a safe
            // output rate supported by ordinary Android encoders.
            extractor = MediaExtractor()
            extractor.setDataSource(context, videoUri, null)

            var audioSourceTrack = -1
            var audioTrackFormat: MediaFormat? = null
            var sourceFrameRate = 24

            for (i in 0 until extractor.trackCount) {
                val trackFormat = extractor.getTrackFormat(i)
                val mime = trackFormat.getString(
                    MediaFormat.KEY_MIME
                ) ?: continue

                if (mime.startsWith("video/")) {
                    if (trackFormat.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                        sourceFrameRate = trackFormat.getInteger(
                            MediaFormat.KEY_FRAME_RATE
                        )
                    }
                }

                if (mime.startsWith("audio/")) {
                    audioSourceTrack = i
                    audioTrackFormat = trackFormat
                }
            }

            val frameRate = sourceFrameRate.coerceIn(12, 30)
            val frameDurationUs = 1_000_000L / frameRate
            val totalDurationUs = (endMs - startMs) * 1000L
            val totalFrames = max(
                1L,
                (totalDurationUs + frameDurationUs - 1L) /
                    frameDurationUs
            )

            val bitRate = max(
                2_000_000,
                (width.toLong() * height * frameRate * 0.12)
                    .toInt()
            )

            val videoFormat = MediaFormat.createVideoFormat(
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
                videoFormat,
                null,
                null,
                MediaCodec.CONFIGURE_FLAG_ENCODE
            )
            encoder.start()

            muxer = MediaMuxer(
                outputFile.absolutePath,
                MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4
            )

            if (audioSourceTrack >= 0 && audioTrackFormat != null) {
                audioTrackIndex = muxer.addTrack(audioTrackFormat)
            }

            val bufferInfo = MediaCodec.BufferInfo()
            var encoderFinished = false
            var frameIndex = 0L

            // Cache the last successfully processed frame. If an
            // occasional retriever read fails, repeat that frame
            // instead of inserting an empty video sample.
            var lastYuv: ByteArray? = null

            while (!encoderFinished) {
                if (cancelled.get()) {
                    throw InterruptedException(
                        "Video processing cancelled."
                    )
                }

                val inputIndex = encoder.dequeueInputBuffer(10_000)

                if (inputIndex >= 0) {
                    val inputBuffer = encoder.getInputBuffer(inputIndex)
                        ?: throw IllegalStateException(
                            "Encoder input buffer unavailable."
                        )

                    inputBuffer.clear()

                    if (frameIndex >= totalFrames) {
                        encoder.queueInputBuffer(
                            inputIndex,
                            0,
                            0,
                            frameIndex * frameDurationUs,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                    } else {
                        val timestampUs = frameIndex * frameDurationUs
                        val sourceTimeMs = startMs + timestampUs / 1000L

                        var frame: Bitmap? = null
                        var scaled: Bitmap? = null
                        var outputBitmap: Bitmap? = null

                        try {
                            frame = if (frameIndex == 0L) {
                                firstFrame
                            } else {
                                retriever.getFrameAtTime(
                                    sourceTimeMs * 1000L,
                                    MediaMetadataRetriever.OPTION_CLOSEST
                                )
                            }

                            val yuv: ByteArray

                            if (frame == null) {
                                // Do not queue an empty sample. Keep the
                                // video continuous with the previous frame.
                                yuv = lastYuv ?: throw IllegalStateException(
                                    "A video frame could not be decoded."
                                )
                            } else {
                                scaled = if (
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

                                                                val swapped =
                                    faceProcessor.processVideoFrame(
                                        scaled,
                                        selectedTargetFaceIndices = null
                                    )

                                if (!swapped.success) {
                                    throw IllegalStateException(
                                        swapped.message
                                    )
                                }

                                outputBitmap = swapped.bitmap
                                    ?: throw IllegalStateException(
                                        "Frame processor returned no bitmap."
                                    )

                                yuv = bitmapToNv12(
                                    outputBitmap,
                                    width,
                                    height
                                )

                                lastYuv = yuv
                                processedFrames++
                            }

                            if (yuv.size > inputBuffer.remaining()) {
                                throw IllegalStateException(
                                    "Encoder input buffer is too small."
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

                            onProgress(
                                ((frameIndex + 1L) * 100L /
                                    totalFrames).toInt().coerceIn(0, 99)
                            )

                        } finally {
                            outputBitmap?.recycle()

                            if (
                                scaled != null &&
                                scaled !== frame
                            ) {
                                scaled.recycle()
                            }

                            if (
                                frame != null &&
                                frame !== firstFrame
                            ) {
                                frame.recycle()
                            }
                        }
                    }

                    frameIndex++
                }

                // Drain all available encoded output after each input.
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
                                    "Encoder format changed unexpectedly."
                                )
                            }

                            videoTrackIndex = muxer.addTrack(
                                encoder.outputFormat
                            )

                            muxer.start()
                            muxerStarted = true
                        }

                        outputIndex >= 0 -> {
                            val outputBuffer =
                                encoder.getOutputBuffer(outputIndex)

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
                                outputBuffer.position(bufferInfo.offset)
                                outputBuffer.limit(
                                    bufferInfo.offset + bufferInfo.size
                                )

                                muxer.writeSampleData(
                                    videoTrackIndex,
                                    outputBuffer,
                                    bufferInfo
                                )
                            }

                            val endOfStream =
                                bufferInfo.flags and
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0

                            encoder.releaseOutputBuffer(
                                outputIndex,
                                false
                            )

                            if (endOfStream) {
                                encoderFinished = true
                                break
                            }
                        }
                    }
                }
            }

            if (!muxerStarted) {
                throw IllegalStateException(
                    "Video encoder did not produce an output format."
                )
            }

            // Copy original audio without re-encoding it.
            if (audioSourceTrack >= 0 && audioTrackIndex >= 0) {
                extractor.selectTrack(audioSourceTrack)

                extractor.seekTo(
                    startMs * 1000L,
                    MediaExtractor.SEEK_TO_CLOSEST_SYNC
                )

                val audioBuffer = ByteBuffer.allocate(2 * 1024 * 1024)
                val audioInfo = MediaCodec.BufferInfo()
                val trimStartUs = startMs * 1000L
                val trimEndUs = endMs * 1000L

                while (true) {
                    if (cancelled.get()) {
                        throw InterruptedException(
                            "Video processing cancelled."
                        )
                    }

                    val sampleTime = extractor.sampleTime
                    if (sampleTime < 0L || sampleTime >= trimEndUs) {
                        break
                    }

                    if (sampleTime < trimStartUs) {
                        if (!extractor.advance()) break
                        continue
                    }

                    audioBuffer.clear()

                    val size = extractor.readSampleData(
                        audioBuffer,
                        0
                    )

                    if (size < 0) break

                    audioInfo.set(
                        0,
                        size,
                        sampleTime - trimStartUs,
                        extractor.sampleFlags
                    )

                    muxer.writeSampleData(
                        audioTrackIndex,
                        audioBuffer,
                        audioInfo
                    )

                    if (!extractor.advance()) break
                }
            }

            onProgress(100)

            ExportResult(
                true,
                outputFile.absolutePath,
                "Video export completed. $processedFrames frames processed.",
                processedFrames
            )

        } catch (e: InterruptedException) {
            ExportResult(
                false,
                message = e.message ?: "Processing cancelled.",
                processedFrames = processedFrames
            )

        } catch (e: Exception) {
            ExportResult(
                false,
                message = "Video export failed: ${
                    e.message ?: e.javaClass.simpleName
                }",
                processedFrames = processedFrames
            )

        } finally {
            try {
                firstFrame?.recycle()
            } catch (_: Exception) {
            }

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
