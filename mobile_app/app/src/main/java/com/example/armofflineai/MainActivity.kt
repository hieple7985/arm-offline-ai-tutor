package com.example.armofflineai

import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var chatContainer: LinearLayout
    private lateinit var inputEditText: EditText
    private lateinit var sendButton: Button
    private var model: Module? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.placeholderText)
        val chatScroll = findViewById<ScrollView>(R.id.chatScroll)
        chatContainer = findViewById(R.id.chatContainer)
        inputEditText = findViewById(R.id.inputEditText)
        sendButton = findViewById(R.id.sendButton)

        sendButton.setOnClickListener {
            val text = inputEditText.text.toString().trim()
            if (text.isEmpty()) {
                return@setOnClickListener
            }

            addMessage(text, true)
            inputEditText.text.clear()

            val reply = generateReply(text)
            addMessage(reply, false)

            chatScroll.post {
                chatScroll.fullScroll(View.FOCUS_DOWN)
            }
        }

        try {
            val loadStart = System.nanoTime()
            val modelPath = assetFilePath("tiny_tutor_torchscript.ptl")
            model = LiteModuleLoader.load(modelPath)
            val loadMs = (System.nanoTime() - loadStart) / 1_000_000.0

            val seqLen = 64
            val inputIds = LongArray(seqLen) { 0L }
            val shape = longArrayOf(1L, seqLen.toLong())
            val inputTensor = Tensor.fromBlob(inputIds, shape)

            val runs = 5
            var totalNanos = 0L
            var outputTensor: Tensor? = null
            repeat(runs) {
                val t0 = System.nanoTime()
                outputTensor = model!!.forward(IValue.from(inputTensor)).toTensor()
                val t1 = System.nanoTime()
                totalNanos += (t1 - t0)
            }

            val avgMs = totalNanos.toDouble() / runs / 1_000_000.0
            val shapeStr = outputTensor!!.shape().joinToString("x")
            val status = "Model loaded on-device. Output shape: $shapeStr\n" +
                    "Load time: %.1f ms, avg inference (seq_len=64): %.1f ms".format(loadMs, avgMs)
            statusText.text = status
            addMessage(
                "Hi, I'm your Arm Offline AI Tutor. You can ask about math, basic ML, or Arm AI.",
                false
            )
        } catch (e: Exception) {
            Log.e("ArmOfflineAi", "Error loading or running model", e)
            statusText.text = "Model error: ${e.message}"
        }
    }

    private fun addMessage(text: String, isUser: Boolean) {
        val messageView = TextView(this)
        messageView.text = text
        messageView.setPadding(24, 16, 24, 16)

        val params = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        params.topMargin = 12

        if (isUser) {
            params.gravity = Gravity.END
            messageView.setBackgroundResource(android.R.color.holo_blue_light)
        } else {
            params.gravity = Gravity.START
            messageView.setBackgroundResource(android.R.color.darker_gray)
        }

        messageView.layoutParams = params
        chatContainer.addView(messageView)
    }

    private fun generateReply(userInput: String): String {
        val normalized = userInput.lowercase()
        val explanation = when {
            normalized.contains("limit") ->
                "Let's talk about limits:\n" +
                        "- Intuition: a limit is the value a function gets close to as x approaches some point.\n" +
                        "- Notation: lim_{x→a} f(x) = L means f(x) can be made arbitrarily close to L when x is close to a.\n" +
                        "- Use: limits let us define continuity and derivatives.\n\n" +
                        "Quick check: what is lim_{x→0} x^2?"
            normalized.contains("derivative") || normalized.contains("differentiate") ->
                "Here's a way to think about derivatives:\n" +
                        "- A derivative is the slope of the tangent line at a point.\n" +
                        "- Formally, it's a limit of the average rate of change over smaller and smaller intervals.\n" +
                        "- In optimization, gradients (collections of derivatives) tell us how to move to reduce loss.\n\n" +
                        "Quick check: what is the derivative of x^2 at x = 3?"
            normalized.contains("gradient") ->
                "About gradients in many dimensions:\n" +
                        "- The gradient is a vector of partial derivatives.\n" +
                        "- It points in the direction of steepest increase of a function.\n" +
                        "- In deep learning, optimizers follow (minus) the gradient to reduce loss.\n\n" +
                        "Quick check: if loss = w^2, what direction should we move w to reduce the loss?"
            normalized.contains("pytorch") || normalized.contains("tensor") || normalized.contains("arm") ->
                "PyTorch on Arm devices:\n" +
                        "- Data is stored as tensors, which are like generalised matrices.\n" +
                        "- PyTorch Mobile / Lite runs these models directly on-device, with no network.\n" +
                        "- On Arm phones, this gives low latency and preserves privacy for learners.\n\n" +
                        "Quick check: what advantage do you see in running this tutor fully offline on your phone?"
            normalized.contains("loss") || normalized.contains("optimizer") || normalized.contains("backprop") ->
                "Training loop essentials:\n" +
                        "- The loss measures how wrong the model's predictions are.\n" +
                        "- Backpropagation computes gradients of the loss w.r.t. all parameters.\n" +
                        "- An optimizer (like SGD or Adam) uses those gradients to update weights.\n\n" +
                        "Quick check: if the loss decreases after an update, did we move roughly along -gradient or +gradient?"
            else ->
                "You can ask me about topics like limits, derivatives, gradients, loss functions, or why on-device ML on Arm is powerful."
        }

        val currentModel = model
        if (currentModel == null) {
            return explanation
        }

        return try {
            val seqLen = 64
            val inputIds = textToIds(userInput, seqLen)
            val shape = longArrayOf(1L, seqLen.toLong())
            val inputTensor = Tensor.fromBlob(inputIds, shape)
            val outputTensor = currentModel.forward(IValue.from(inputTensor)).toTensor()
            val shapeStr = outputTensor.shape().joinToString("x")
            "$explanation\n\n(The tiny transformer just processed your question on-device with output shape $shapeStr.)"
        } catch (e: Exception) {
            Log.e("ArmOfflineAi", "Error during inference", e)
            explanation
        }
    }

    private fun textToIds(text: String, seqLen: Int): LongArray {
        val result = LongArray(seqLen) { 0L }
        val limit = minOf(seqLen, text.length)
        for (i in 0 until limit) {
            val code = text[i].code.coerceIn(0, 31999)
            result[i] = code.toLong()
        }
        return result
    }

    private fun assetFilePath(assetName: String): String {
        val file = File(filesDir, assetName)
        if (file.exists() && file.length() > 0) {
            return file.absolutePath
        }

        try {
            assets.open(assetName).use { inputStream ->
                FileOutputStream(file).use { outputStream ->
                    val buffer = ByteArray(4 * 1024)
                    while (true) {
                        val read = inputStream.read(buffer)
                        if (read == -1) break
                        outputStream.write(buffer, 0, read)
                    }
                    outputStream.flush()
                }
            }
        } catch (e: IOException) {
            throw RuntimeException("Error processing asset $assetName to file path", e)
        }

        return file.absolutePath
    }
}
