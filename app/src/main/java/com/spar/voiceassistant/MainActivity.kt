package com.spar.voiceassistant

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.MotionEvent
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.spar.voiceassistant.engine.AudioEngine
import com.spar.voiceassistant.engine.NeuralNetwork
import com.spar.voiceassistant.engine.WakeWordDetector

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var predictionText: TextView
    private lateinit var commandNameInput: EditText
    private lateinit var recordedDataStats: TextView
    
    private val wakeWordDetector = WakeWordDetector()
    private var audioEngine: AudioEngine? = null

    // Dynamic Engine Data
    private var myNetwork: NeuralNetwork? = null
    private val commandNames = mutableListOf<String>()
    private val trainingInputs = mutableListOf<DoubleArray>()
    private val trainingLabels = mutableListOf<Int>() // Stores index of commandNames

    private var currentRecordingMode = 0 // 0=None, 1=WakeWord, 2=DynamicCommand
    private val audioBuffer = mutableListOf<Short>()
    private val liveBuffer = mutableListOf<Short>()

    private var isAwake = false
    private var isNetworkTrained = false

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        predictionText = findViewById(R.id.predictionText)
        commandNameInput = findViewById(R.id.commandNameInput)
        recordedDataStats = findViewById(R.id.recordedDataStats)

        // Permission Check
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        } else {
            setupEngine()
        }

        // Button Listeners
        findViewById<Button>(R.id.btnRecordTemplate).setOnTouchListener { _, e -> 
            handleTouch(e, 1) 
            true 
        }
        
        findViewById<Button>(R.id.btnRecordCommand).setOnTouchListener { _, e -> 
            handleTouch(e, 2) 
            true 
        }

        findViewById<Button>(R.id.btnTrainNetwork).setOnClickListener {
            trainMyNetwork()
        }
    }

    private fun handleTouch(event: MotionEvent, mode: Int) {
        when (event.action) {
            MotionEvent.ACTION_DOWN -> {
                if (mode == 2) {
                    val cmdName = commandNameInput.text.toString().trim()
                    if (cmdName.isEmpty()) {
                        statusText.text = "Error: Pehle command ka naam likhein!"
                        return
                    }
                    statusText.text = "Recording: $cmdName..."
                } else {
                    statusText.text = "Recording Wake Word..."
                }

                audioEngine?.stopListening()
                audioBuffer.clear()
                currentRecordingMode = mode
                audioEngine?.startListening()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (currentRecordingMode == 0) return // In case of error above
                
                audioEngine?.stopListening()
                
                if (audioBuffer.size > 8000) {
                    processRecordedData(mode)
                } else {
                    statusText.text = "Error: Button ko thodi der daba kar rakhein."
                }
                
                // Resume background listening
                currentRecordingMode = 0
                liveBuffer.clear()
                audioEngine?.startListening()
            }
        }
    }

    private fun processRecordedData(mode: Int) {
        val audioArray = audioBuffer.toShortArray()
        
        if (mode == 1) {
            wakeWordDetector.saveWakeWordTemplate(audioArray)
            statusText.text = "Wake Word Saved! Ab Commands add karein."
            return
        }

        if (mode == 2) {
            val cmdName = commandNameInput.text.toString().trim().uppercase()
            
            // Check if this command name is new
            var labelIndex = commandNames.indexOf(cmdName)
            if (labelIndex == -1) {
                commandNames.add(cmdName)
                labelIndex = commandNames.size - 1
            }

            // --- DATA AUGMENTATION (1 Sample becomes 4 Samples) ---
            
            // 1. Original Audio
            trainingInputs.add(convertAudioToNetworkInput(audioArray))
            trainingLabels.add(labelIndex)

            // 2. Quiet Audio (Volume 50%)
            val quietAudio = ShortArray(audioArray.size) { i -> (audioArray[i] * 0.5).toInt().toShort() }
            trainingInputs.add(convertAudioToNetworkInput(quietAudio))
            trainingLabels.add(labelIndex)

            // 3. Loud Audio (Volume 150%)
            val loudAudio = ShortArray(audioArray.size) { i -> 
                val loud = audioArray[i] * 1.5
                // Prevent overflow beyond Short limits
                loud.coerceIn(Short.MIN_VALUE.toDouble(), Short.MAX_VALUE.toDouble()).toInt().toShort() 
            }
            trainingInputs.add(convertAudioToNetworkInput(loudAudio))
            trainingLabels.add(labelIndex)

            // 4. Noisy Audio (Simulating Background Noise)
            val noisyAudio = ShortArray(audioArray.size) { i -> 
                val noise = (-500..500).random()
                val withNoise = audioArray[i] + noise
                withNoise.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            }
            trainingInputs.add(convertAudioToNetworkInput(noisyAudio))
            trainingLabels.add(labelIndex)
            
            // Update UI Stats
            val totalSamples = trainingInputs.size
            val uniqueCommands = commandNames.size
            recordedDataStats.text = "Total Samples: $totalSamples | Unique Commands: $uniqueCommands"
            statusText.text = "Data Augmented! (1 Recording = 4 Samples generated for '$cmdName')"
        }
    }

    private fun convertAudioToNetworkInput(audio: ShortArray): DoubleArray {
        val features = wakeWordDetector.extractFeatures(audio)
        val flatInput = DoubleArray(260) { 0.0 }
        
        // Take first 20 frames (13 features each = 260)
        var idx = 0
        for (i in 0 until minOf(20, features.size)) {
            for (j in 0 until 13) {
                flatInput[idx++] = features[i][j]
            }
        }
        return flatInput
    }

    private fun trainMyNetwork() {
        val uniqueCommands = commandNames.size
        if (uniqueCommands < 2) {
            statusText.text = "Error: Kam se kam 2 alag commands add karein!"
            return
        }
        
        statusText.text = "Training Network with $uniqueCommands Commands... Please wait."
        
        // Dynamically create network size based on number of unique commands
        myNetwork = NeuralNetwork(260, 64, uniqueCommands)
        
        Thread {
            // Run 500 Epochs
            for (epoch in 1..500) {
                for (i in trainingInputs.indices) {
                    // Create One-Hot Target Array dynamically
                    val targetArray = DoubleArray(uniqueCommands) { 0.0 }
                    val labelIndex = trainingLabels[i]
                    targetArray[labelIndex] = 1.0 // Set 1.0 for the correct command
                    
                    myNetwork?.train(trainingInputs[i], targetArray, 0.1)
                }
            }
            isNetworkTrained = true
            
            runOnUiThread {
                statusText.text = "Training Complete! Assistant is Ready."
            }
        }.start()
    }

    private fun setupEngine() {
        audioEngine = AudioEngine { audioChunk ->
            if (currentRecordingMode != 0) {
                audioBuffer.addAll(audioChunk.toList())
                return@AudioEngine
            }

            liveBuffer.addAll(audioChunk.toList())
            if (liveBuffer.size >= 16000) {
                val chunk = liveBuffer.take(16000).toShortArray()
                
                val overlap = liveBuffer.takeLast(8000)
                liveBuffer.clear()
                liveBuffer.addAll(overlap)

                if (!isAwake) {
                    if (wakeWordDetector.checkLiveAudioForWakeWord(chunk)) {
                        isAwake = true
                        runOnUiThread {
                            statusText.text = "🌟 Awake! Listening for Command..."
                            predictionText.text = "..."
                        }
                    }
                } else {
                    // Assistant is Awake!
                    if (isNetworkTrained && myNetwork != null) {
                        val input = convertAudioToNetworkInput(chunk)
                        val probabilities = myNetwork!!.predict(input)
                        
                        // Find the command with the highest probability
                        var bestIndex = 0
                        var highestProb = 0.0
                        for (i in probabilities.indices) {
                            if (probabilities[i] > highestProb) {
                                highestProb = probabilities[i]
                                bestIndex = i
                            }
                        }
                        
                        runOnUiThread {
                            if (highestProb > 0.7) { // 70% confidence threshold
                                val detectedCommand = commandNames[bestIndex]
                                predictionText.text = "You said: $detectedCommand (Prob: ${(highestProb*100).toInt()}%)"
                            } else {
                                predictionText.text = "Not sure... Try again."
                            }
                            statusText.text = "Going back to sleep..."
                        }
                    } else {
                        runOnUiThread { predictionText.text = "Network not trained yet!" }
                    }
                    
                    isAwake = false
                }
            }
        }
        audioEngine?.startListening()
    }
}
