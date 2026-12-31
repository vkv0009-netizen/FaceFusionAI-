
package com.facefusion.ai

import android.content.Context
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File

class FaceSwapEngine(context: Context) : AutoCloseable {

    private val modelDirectory = File(context.filesDir, "models")
    private val environment = OrtEnvironment.getEnvironment()

    private val sessions = mutableMapOf<String, OrtSession>()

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

        return requiredModels.map { name ->
            val file = File(modelDirectory, name)

            if (!file.exists() || file.length() == 0L) {
                return@map ModelStatus(
                    name = name,
                    loaded = false,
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
                    name = name,
                    loaded = true,
                    inputs = describeNodes(session.inputInfo),
                    outputs = describeNodes(session.outputInfo)
                )

            } catch (e: Exception) {
                ModelStatus(
                    name = name,
                    loaded = false,
                    error = e.message ?: "Unknown ONNX error"
                )
            }
        }
    }

    fun isReady(): Boolean {
        return listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        ).all { sessions.containsKey(it) }
    }

    override fun close() {
        sessions.values.forEach {
            try {
                it.close()
            } catch (_: Exception) {
            }
        }
        sessions.clear()
    }
}
