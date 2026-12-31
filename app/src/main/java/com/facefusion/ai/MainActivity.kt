package com.facefusion.ai

import android.graphics.Bitmap
import android.graphics.drawable.Drawable
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {

    private lateinit var sourceImageContainer: LinearLayout
    private lateinit var targetImageContainer: LinearLayout
    private lateinit var resultImageView: ImageView
    private lateinit var saveButton: Button
    private lateinit var swapButton: Button
    private lateinit var statusText: TextView

    private var selectedSourceFaceIndex: Int = -1
    private var selectedTargetFaceIndices = mutableSetOf<Int>()
    
    private var sourceBitmap: Bitmap? = null
    private var targetBitmap: Bitmap? = null
    private var resultBitmap: Bitmap? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        setupUI()
    }

    private fun setupUI() {
        sourceImageContainer = findViewById(R.id.source_container)
        targetImageContainer = findViewById(R.id.target_container)
        resultImageView = findViewById(R.id.result_preview)
        saveButton = findViewById(R.id.btn_save)
        swapButton = findViewById(R.id.btn_swap)
        statusText = findViewById(R.id.txt_status)

        saveButton.isEnabled = false
        
        swapButton.setOnClickListener {
            performSwap()
        }

        saveButton.setOnClickListener {
            saveResultToGallery()
        }
    }

    private fun onSourceImageSelected(bitmap: Bitmap) {
        sourceBitmap = bitmap
        detectFaces(bitmap, isSource = true)
    }

    private fun onTargetImageSelected(bitmap: Bitmap) {
        targetBitmap = bitmap
        detectFaces(bitmap, isSource = false)
    }

    private fun detectFaces(bitmap: Bitmap, isSource: Boolean) {
        val detector = FaceDetector(this)
        val faces = detector.detect(bitmap)
        
        val container = if (isSource) sourceImageContainer else targetImageContainer
        container.removeAllViews()

        faces.forEachIndexed { index, face ->
            val thumbnail = Bitmap.createBitmap(bitmap, face.x, face.y, face.width, face.height)
            val iv = ImageView(this)
            iv.setImageBitmap(thumbnail)
            iv.setPadding(4, 4, 4, 4)
            
            val layout = LinearLayout(this)
            layout.orientation = LinearLayout.HORIZONTAL
            layout.addView(iv)
            
            val tv = TextView(this)
            tv.text = "Face ${index + 1}"
            layout.addView(tv)

            layout.setOnClickListener {
                if (isSource) {
                    selectedSourceFaceIndex = index
                    updateSelectionUI(isSource = true)
                } else {
                    if (selectedTargetFaceIndices.contains(index)) {
                        selectedTargetFaceIndices.remove(index)
                    } else {
                        selectedTargetFaceIndices.add(index)
                    }
                    updateSelectionUI(isSource = false)
                }
            }
            container.addView(layout)
        }
    }

    private fun updateSelectionUI(isSource: Boolean) {
        // Logic to highlight selected thumbnails with a border or overlay
        // Implementation depends on specific view IDs used in the layout
    }

    private fun performSwap() {
        if (selectedSourceFaceIndex == -1) {
            statusText.text = "Please select exactly one source face."
            return
        }
        if (selectedTargetFaceIndices.isEmpty()) {
            statusText.text = "Please select at least one target face."
            return
        }

        statusText.text = "Processing swap..."
        
        val processor = FaceSwapProcessor(this)
        val result = processor.swapFaces(
