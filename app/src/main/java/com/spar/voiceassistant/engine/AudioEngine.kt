package com.spar.voiceassistant.engine

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.concurrent.thread

/**
 * 100% Scratch Audio Engine
 * Reads raw microphone data without taking Audio Focus (won't stop background music).
 */
class AudioEngine(private val onAudioDataReceived: (ShortArray) -> Unit) {

    private var audioRecord: AudioRecord? = null
    private var isRecording = false
    private val sampleRate = 16000 // 16kHz is standard for speech recognition
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private val bufferSize = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)

    @SuppressLint("MissingPermission")
    fun startListening() {
        if (isRecording) return

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, // Doesn't pause other apps' music
            sampleRate,
            channelConfig,
            audioFormat,
            bufferSize
        )

        audioRecord?.startRecording()
        isRecording = true

        thread {
            val audioBuffer = ShortArray(bufferSize)
            while (isRecording) {
                val readResult = audioRecord?.read(audioBuffer, 0, audioBuffer.size) ?: 0
                if (readResult > 0) {
                    // Send raw audio data to the math processor
                    onAudioDataReceived(audioBuffer.copyOf(readResult))
                }
            }
        }
    }

    fun stopListening() {
        isRecording = false
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null
    }
}
