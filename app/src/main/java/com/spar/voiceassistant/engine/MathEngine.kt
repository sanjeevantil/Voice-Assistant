package com.spar.voiceassistant.engine

import kotlin.math.cos
import kotlin.math.sin

/**
 * 100% Scratch Math Engine for Speech
 * Performs Fast Fourier Transform (FFT) to convert Sound Waves to Frequencies.
 */
object MathEngine {

    // A basic Radix-2 Cooley-Tukey FFT implementation in Pure Kotlin
    fun computeFFT(realInput: DoubleArray): DoubleArray {
        val n = realInput.size
        // FFT needs power of 2 length. For simplicity, assuming padded input.
        var real = realInput.copyOf()
        var imag = DoubleArray(n) { 0.0 }

        var j = 0
        for (i in 0 until n - 1) {
            if (i < j) {
                val tempR = real[i]
                real[i] = real[j]
                real[j] = tempR
            }
            var m = n / 2
            while (m <= j) {
                j -= m
                m /= 2
            }
            j += m
        }

        var len = 2
        while (len <= n) {
            val angle = -2.0 * Math.PI / len
            val wLenR = cos(angle)
            val wLenI = sin(angle)
            var i = 0
            while (i < n) {
                var wR = 1.0
                var wI = 0.0
                for (k in 0 until len / 2) {
                    val uR = real[i + k]
                    val uI = imag[i + k]
                    val vR = real[i + k + len / 2] * wR - imag[i + k + len / 2] * wI
                    val vI = real[i + k + len / 2] * wI + imag[i + k + len / 2] * wR
                    real[i + k] = uR + vR
                    imag[i + k] = uI + vI
                    real[i + k + len / 2] = uR - vR
                    imag[i + k + len / 2] = uI - vI
                    val nextWr = wR * wLenR - wI * wLenI
                    wI = wR * wLenI + wI * wLenR
                    wR = nextWr
                }
                i += len
            }
            len *= 2
        }

        // Return magnitude
        val magnitude = DoubleArray(n / 2)
        for (i in 0 until n / 2) {
            magnitude[i] = Math.sqrt(real[i] * real[i] + imag[i] * imag[i])
        }
        return magnitude
    }
}
