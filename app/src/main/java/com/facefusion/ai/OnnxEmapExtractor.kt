
package com.facefusion.ai

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

object OnnxEmapExtractor {

    private data class Field(
        val number: Int,
        val wire: Int,
        val start: Long,
        val end: Long,
        val value: Long? = null
    )

    private data class Tensor(
        val dims: List<Long>,
        val dataType: Long,
        val rawStart: Long?,
        val rawLength: Long,
        val floats: List<Pair<Long, Long>>
    )

    fun extract(file: File): FloatArray {
        require(file.isFile && file.length() > 0L) {
            "inswapper_128.onnx is missing or empty."
        }

        RandomAccessFile(file, "r").use { f ->
            val fileEnd = f.length()
            f.seek(0L)

            var graph: Pair<Long, Long>? = null

            while (f.filePointer < fileEnd) {
                val field = nextField(f, fileEnd) ?: break

                if (field.number == 7 && field.wire == 2) {
                    graph = field.start to field.end
                    break
                }

                f.seek(field.end)
            }

            val graphRange = graph
                ?: error("ONNX graph was not found.")

            val tensor = findLastEmap(
                f,
                graphRange.first,
                graphRange.second
            ) ?: error(
                "No 512x512 EMAP matrix was found in ONNX initializers."
            )

            require(tensor.dataType == 1L) {
                "EMAP is not a FLOAT32 tensor. Data type: ${tensor.dataType}"
            }

            val count = 512 * 512

            if (tensor.rawStart != null) {
                require(tensor.rawLength == count.toLong() * 4L) {
                    "Invalid EMAP raw data size: ${tensor.rawLength}"
                }

                val bytes = ByteArray(count * 4)

                f.seek(tensor.rawStart)
                f.readFully(bytes)

                val buffer = ByteBuffer.wrap(bytes)
                    .order(ByteOrder.LITTLE_ENDIAN)

                return FloatArray(count) {
                    buffer.float
                }.also(::validate)
            }

            val output = FloatArray(count)
            var index = 0

            for ((start, length) in tensor.floats) {
                f.seek(start)
                val stop = start + length

                while (f.filePointer < stop) {
                    require(index < count) {
                        "EMAP contains too many values."
                    }

                    require(stop - f.filePointer >= 4L) {
                        "Invalid EMAP float data."
                    }

                    output[index++] = readFloat(f)
                }
            }

            require(index == count) {
                "EMAP contains $index values; expected $count."
            }

            validate(output)
            return output
        }
    }

    private fun findLastEmap(
        f: RandomAccessFile,
        start: Long,
        end: Long
    ): Tensor? {
        f.seek(start)

        var candidate: Tensor? = null

        while (f.filePointer < end) {
            val field = nextField(f, end) ?: break

            if (field.number == 5 && field.wire == 2) {
                val tensor = readTensor(
                    f,
                    field.start,
                    field.end
                )

                if (tensor.dims == listOf(512L, 512L)) {
                    candidate = tensor
                }
            }

            f.seek(field.end)
        }

        return candidate
    }

    private fun readTensor(
        f: RandomAccessFile,
        start: Long,
        end: Long
    ): Tensor {
        val dims = mutableListOf<Long>()
        val floats = mutableListOf<Pair<Long, Long>>()

        var dataType = -1L
        var rawStart: Long? = null
        var rawLength = 0L

        f.seek(start)

        while (f.filePointer < end) {
            val field = nextField(f, end) ?: break

            when {
                field.number == 1 && field.wire == 0 -> {
                    field.value?.let(dims::add)
                }

                field.number == 1 && field.wire == 2 -> {
                    f.seek(field.start)

                    while (f.filePointer < field.end) {
                        dims.add(readVarint(f, field.end))
                    }
                }

                field.number == 2 && field.wire == 0 -> {
                    dataType = field.value ?: -1L
                }

                // TensorProto.raw_data is field 10.
                field.number == 10 && field.wire == 2 -> {
                    rawStart = field.start
                    rawLength = field.end - field.start
                }

                // TensorProto.float_data is field 4.
                field.number == 4 && field.wire == 2 -> {
                    floats.add(
                        field.start to (field.end - field.start)
                    )
                }

                field.number == 4 && field.wire == 5 -> {
                    floats.add(field.start to 4L)
                }
            }

            f.seek(field.end)
        }

        return Tensor(
            dims = dims,
            dataType = dataType,
            rawStart = rawStart,
            rawLength = rawLength,
            floats = floats
        )
    }

    private fun nextField(
        f: RandomAccessFile,
        limit: Long
    ): Field? {
        if (f.filePointer >= limit) return null

        val tag = readVarint(f, limit)
        val number = (tag ushr 3).toInt()
        val wire = (tag and 7L).toInt()

        require(number > 0) {
            "Invalid ONNX protobuf tag."
        }

        return when (wire) {
            0 -> {
                val value = readVarint(f, limit)

                Field(
                    number,
                    wire,
                    f.filePointer,
                    f.filePointer,
                    value
                )
            }

            1 -> {
                val start = f.filePointer
                val end = start + 8L

                require(end <= limit) {
                    "Invalid fixed64 protobuf field."
                }

                Field(number, wire, start, end)
            }

            2 -> {
                val length = readVarint(f, limit)
                val start = f.filePointer
                val end = start + length

                require(
                    length >= 0L &&
                    end >= start &&
                    end <= limit
                ) {
                    "Invalid ONNX protobuf field length."
                }

                Field(number, wire, start, end)
            }

            5 -> {
                val start = f.filePointer
                val end = start + 4L

                require(end <= limit) {
                    "Invalid fixed32 protobuf field."
                }

                Field(number, wire, start, end)
            }

            else -> error(
                "Unsupported protobuf wire type: $wire"
            )
        }
    }

    private fun readVarint(
        f: RandomAccessFile,
        limit: Long
    ): Long {
        var result = 0L
        var shift = 0

        while (f.filePointer < limit && shift < 64) {
            val value = f.readUnsignedByte()

            result = result or (
                (value and 0x7F).toLong() shl shift
            )

            if ((value and 0x80) == 0) {
                return result
            }

            shift += 7
        }

        error("Invalid ONNX protobuf varint.")
    }

    private fun readFloat(
        f: RandomAccessFile
    ): Float {
        val bytes = ByteArray(4)
        f.readFully(bytes)

        return ByteBuffer.wrap(bytes)
            .order(ByteOrder.LITTLE_ENDIAN)
            .float
    }

    private fun validate(values: FloatArray) {
        require(values.size == 512 * 512) {
            "EMAP must contain 262144 values."
        }

        require(values.all { it.isFinite() }) {
            "EMAP contains invalid values."
        }

        require(values.any { it != 0f }) {
            "EMAP matrix contains only zero values."
        }
    }
}
