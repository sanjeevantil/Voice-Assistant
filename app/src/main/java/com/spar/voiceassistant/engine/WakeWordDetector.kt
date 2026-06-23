package com.spar.voiceassistant.engine

import kotlin.math.*

/**
 * 100% Scratch Wake Word Detector using Dynamic Time Warping (DTW).
 * Compare live microphone frequencies against a saved template.
 */
class WakeWordDetector {

    // Threshold: Agar distance isse kam hai, toh Wake Word match ho gaya!
    private val MATCH_THRESHOLD = 50.0 
    
    // Yahan hum Wake Word ki pre-recorded frequencies save karenge
    private var wakeWordTemplate: List<DoubleArray>? = null

    /**
     * Step 1: User ek bar app mein "Hello Assistant" bol kar save karega.
     * Ye uski awaz ka mathematical pattern banayega.
     */
    fun saveWakeWordTemplate(audioData: ShortArray) {
        wakeWordTemplate = extractFeatures(audioData)
    }

    /**
     * Step 2: Live microphone data ko continuously check karna.
     */
    fun checkLiveAudioForWakeWord(liveAudio: ShortArray): Boolean {
        val template = wakeWordTemplate ?: return false
        val liveFeatures = extractFeatures(liveAudio)
        
        // Agar live data bohot chota hai, skip.
        if (liveFeatures.isEmpty()) return false

        // Dynamic Time Warping (DTW) se dono aawazon ki similarity check karna
        val distance = computeDTWDistance(template, liveFeatures)
        
        return distance < MATCH_THRESHOLD
    }

    /**
     * Mathematical Feature Extraction: Audio -> Frames -> FFT -> Energy
     * Made public so Neural Network can use the same features!
     */
    fun extractFeatures(audioData: ShortArray): List<DoubleArray> {
        val frameSize = 512 // Approx 32ms at 16kHz
        val features = mutableListOf<DoubleArray>()
        
        var i = 0
        while (i + frameSize <= audioData.size) {
            val frame = DoubleArray(frameSize)
            for (j in 0 until frameSize) {
                // Hamming Window to smooth the signal edges
                val window = 0.54 - 0.46 * cos(2 * PI * j / (frameSize - 1))
                frame[j] = audioData[i + j].toDouble() * window
            }
            
            // FFT calculation from MathEngine
            val magnitudes = MathEngine.computeFFT(frame)
            
            // For simplicity in scratch, we use basic spectral energy bins instead of full Mel-Filterbank.
            val numBins = 13 // 13 MFCC-like features
            val binSize = magnitudes.size / numBins
            val compressedFeatures = DoubleArray(numBins)
            
            for (b in 0 until numBins) {
                var sum = 0.0
                for (k in 0 until binSize) {
                    sum += magnitudes[b * binSize + k]
                }
                // Log energy
                compressedFeatures[b] = if (sum > 0) log10(sum) else 0.0
            }
            
            features.add(compressedFeatures)
            i += frameSize / 2 // 50% Overlap
        }
        return features
    }

    /**
     * Dynamic Time Warping (DTW): 
     * Ye algo aawaz ki speed (fast ya slow bolna) ko adjust karke match karta hai.
     */
    private fun computeDTWDistance(template: List<DoubleArray>, live: List<DoubleArray>): Double {
        val n = template.size
        val m = live.size
        
        val dtw = Array(n + 1) { DoubleArray(m + 1) { Double.MAX_VALUE } }
        dtw[0][0] = 0.0
        
        for (i in 1..n) {
            for (j in 1..m) {
                val cost = euclideanDistance(template[i - 1], live[j - 1])
                val minPrev = min(dtw[i - 1][j], min(dtw[i][j - 1], dtw[i - 1][j - 1]))
                dtw[i][j] = cost + minPrev
            }
        }
        
        // Normalize distance by path length
        return dtw[n][m] / (n + m)
    }

    private fun euclideanDistance(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) {
            val diff = a[i] - b[i]
            sum += diff * diff
        }
        return sqrt(sum)
    }
}
