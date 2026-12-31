
package com.facefusion.ai

import java.nio.ByteBuffer
import java.nio.ByteOrder

object OnnxEmapExtractor {

    fun extract(onnxFile: java.io.File): FloatArray {
        require(onnxFile.exists()) {
            "inswapper_128.onnx not found"
        }

        val model = onnxFile.readBytes()
        val graph = findMessage(model, 7)
            ?: error("ONNX graph not found")

        val initializers = findMessages(graph, 5)

        for (tensor in initializers) {
            val dimensions = readDimensions(tensor)

            if (dimensions != listOf(512L, 512L)) continue

            val raw = findMessage(tensor, 9)

            if (raw != null && raw.size == 512 * 512 * 4) {
                val buffer = ByteBuffer.wrap(raw)
                    .order(ByteOrder.LITTLE_ENDIAN)

                return FloatArray(512 * 512) {
                    buffer.float
                }
            }

            val floats = readFloatData(tensor)

            if (floats.size == 512 * 512) {
                return floats
            }
        }

        error("512x512 EMAP matrix not found in inswapper_128.onnx")
    }

    private data class Field(
        val number: Int,
        val wire: Int,
        val bytes: ByteArray? = null,
        val value: Long = 0
    )

    private fun fields(data: ByteArray): List<Field> {
        val result = mutableListOf<Field>()
        var position = 0

        while (position < data.size) {
            val tag = readVarint(data, position)
            position = tag.second

            val number = (tag.first shr 3).toInt()
            val wire = (tag.first and 7).toInt()

            if (number == 0) break

            when (wire) {
                0 -> {
                    val value = readVarint(data, position)
                    position = value.second
                    result.add(Field(number, wire, value = value.first))
                }

                1 -> {
                    require(position + 8 <= data.size)
                    result.add(Field(number, wire))
                    position += 8
                }

                2 -> {
                    val length = readVarint(data, position)
                    position = length.second
                    val size = length.first.toInt()

                    require(size >= 0 && position + size <= data.size)

                    val bytes = data.copyOfRange(
                        position,
                        position + size
                    )

                    result.add(Field(number, wire, bytes))
                    position += size
                }

                5 -> {
                    require(position + 4 <= data.size)
                    val bytes = data.copyOfRange(
                        position,
                        position + 4
                    )
                    result.add(Field(number, wire, bytes))
                    position += 4
                }

                else -> error("Unsupported ONNX protobuf wire type: $wire")
            }
        }

        return result
    }

    private fun readVarint(
        data: ByteArray,
        start: Int
    ): Pair<Long, Int> {
        var result = 0L
        var shift = 0
        var position = start

        while (position < data.size && shift < 64) {
            val byte = data[position++].toInt() and 0xFF
            result = result or
                ((byte and 0x7F).toLong() shl shift)

            if ((byte and 0x80) == 0) {
                return Pair(result, position)
            }

            shift += 7
        }

        error("Invalid ONNX protobuf varint")
    }

    private fun findMessage(
        data: ByteArray,
        fieldNumber: Int
    ): ByteArray? {
        return fields(data).firstOrNull {
            it.number == fieldNumber && it.wire == 2
        }?.bytes
    }

    private fun findMessages(
        data: ByteArray,
        fieldNumber: Int
    ): List<ByteArray> {
        return fields(data).filter {
            it.number == fieldNumber && it.wire == 2
        }.mapNotNull { it.bytes }
    }

    private fun readDimensions(tensor: ByteArray): List<Long> {
        val result = mutableListOf<Long>()

        for (field in fields(tensor)) {
            if (field.number != 1) continue

            if (field.wire == 2) {
                val bytes = field.bytes ?: continue
                var position = 0

                while (position < bytes.size) {
                    val value = readVarint(bytes, position)
                    result.add(value.first)
                    position = value.second
                }
            } else if (field.wire == 0) {
                result.add(field.value)
            }
        }

        return result
    }

    private fun readFloatData(tensor: ByteArray): FloatArray {
        val result = mutableListOf<Float>()

        for (field in fields(tensor)) {
            if (field.number != 4) continue

            if (field.wire == 2) {
                val bytes = field.bytes ?: continue
                if (bytes.size % 4 != 0) continue

                val buffer = ByteBuffer.wrap(bytes)
                    .order(ByteOrder.LITTLE_ENDIAN)

                while (buffer.remaining() >= 4) {
                    result.add(buffer.float)
                }
            } else if (field.wire == 5) {
                val bytes = field.bytes ?: continue
                result.add(
                    ByteBuffer.wrap(bytes)
                        .order(ByteOrder.LITTLE_ENDIAN)
                        .float
                )
            }
        }

        return result.toFloatArray()
    }
}
