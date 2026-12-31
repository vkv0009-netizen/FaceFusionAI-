
package com.facefusion.ai

import android.content.Context
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

class FaceSwapEngine(context: Context) : AutoCloseable {

    private val modelDirectory = File(context.filesDir, "models")
    private val environment = OrtEnvironment.getEnvironment()

    private var detector: OrtSession? = null
    private var recognizer: OrtSession? = null
    private var swapper: OrtSession? = null

    data class ModelStatus(
        val name: String,
        val loaded: Boolean,
        val inputs: List<String> = emptyList(),
        val outputs: List<String> = emptyList(),
        val error: String? = null
    )

    fun loadModels(): List<ModelStatus> {
        val results = mutableListOf<ModelStatus>()

        val requiredModels = listOf(
            "det_10g.onnx",
            "w600k_r50.onnx",
            "inswapper_128.onnx"
        )

        for (name in requiredModels) {
            val file = File(modelDirectory, name)

            if (!file.exists() || file.length() == 0L) {
                results.add(
                    ModelStatus(
                        name = name,
                        loaded = false,
                        error = "Model file missing or empty"
                    )
                )
                continue
            }

            try {
                val options = OrtSession.SessionOptions()

                val session = environment.createSession(
                    file.absolutePath,
                    options
                )

                options.close()

                when (name) {
                    "det_10g.onnx" -> detector = session
                    "w600k_r50.onnx" -> recognizer = session
                    "inswapper_128.onnx" -> swapper = session
                }

                results.add(
                    ModelStatus(
                        name = name,
                        loaded = true,
                        inputs = session.inputNames.toList(),
                        outputs = session.outputNames.toList()
                    )
                )

            } catch (e: Exception) {
                results.add(
                    ModelStatus(
                        name = name,
                        loaded = false,
                        error = e.message ?: "Unknown ONNX error"
                    )
                )
            }
        }

        return results
    }

    fun isReady(): Boolean {
        return detector != null &&
            recognizer != null &&
            swapper != null
    }

    override fun close() {
        detector?.close()
        recognizer?.close()
        swapper?.close()

        detector = null
        recognizer = null
        swapper = null
    }
}
