package com.spar.voiceassistant.engine

import kotlin.random.Random

/**
 * 100% Scratch Pure Kotlin Neural Network (Speaker Dependent)
 * Includes Forward Pass (Predict) and Backward Pass (Train)
 */
class NeuralNetwork(val inputNodes: Int, val hiddenNodes: Int, val outputNodes: Int) {

    var weightsInputHidden: Matrix
    var weightsHiddenOutput: Matrix
    var biasHidden: Matrix
    var biasOutput: Matrix

    init {
        // Initialize weights with small random values
        weightsInputHidden = Matrix(inputNodes, hiddenNodes)
        for (i in 0 until weightsInputHidden.data.size) weightsInputHidden.data[i] = Random.nextDouble(-0.5, 0.5)

        weightsHiddenOutput = Matrix(hiddenNodes, outputNodes)
        for (i in 0 until weightsHiddenOutput.data.size) weightsHiddenOutput.data[i] = Random.nextDouble(-0.5, 0.5)

        biasHidden = Matrix(1, hiddenNodes)
        for (i in 0 until biasHidden.data.size) biasHidden.data[i] = Random.nextDouble(-0.5, 0.5)

        biasOutput = Matrix(1, outputNodes)
        for (i in 0 until biasOutput.data.size) biasOutput.data[i] = Random.nextDouble(-0.5, 0.5)
    }

    /**
     * Prediction (Forward Pass)
     */
    fun predict(inputArray: DoubleArray): DoubleArray {
        val inputs = Matrix(1, inputNodes, inputArray)

        // Hidden Layer
        val hiddenInputs = (inputs * weightsInputHidden) + biasHidden
        val hiddenOutputs = hiddenInputs.applySigmoid()

        // Output Layer
        val finalInputs = (hiddenOutputs * weightsHiddenOutput) + biasOutput
        val finalOutputs = finalInputs.applySoftmax()

        return finalOutputs.data
    }

    /**
     * Backpropagation (Sikhne ka mathematical algorithm)
     * Ye error ko piche ki taraf bhej kar weights ko correct karta hai.
     */
    fun train(inputArray: DoubleArray, targetArray: DoubleArray, learningRate: Double) {
        val inputs = Matrix(1, inputNodes, inputArray)
        val targets = Matrix(1, outputNodes, targetArray)

        // --- FORWARD PASS ---
        val hiddenInputs = (inputs * weightsInputHidden) + biasHidden
        val hiddenOutputs = hiddenInputs.applySigmoid()

        val finalInputs = (hiddenOutputs * weightsHiddenOutput) + biasOutput
        val finalOutputs = finalInputs.applySoftmax()

        // --- CALCULATE ERRORS ---
        // Output Error = Targets - FinalOutputs
        val outputErrors = targets - finalOutputs

        // Hidden Error = Transpose(WeightsHiddenOutput) * OutputErrors
        val weightsHiddenOutputT = weightsHiddenOutput.transpose()
        val hiddenErrors = outputErrors * weightsHiddenOutputT

        // --- BACKWARD PASS (Adjust Weights & Biases) ---
        
        // 1. Output Layer Adjustments
        // Gradient = learningRate * OutputError * finalOutputs_derivative
        // Note: For Softmax + Cross Entropy, the derivative simplification allows direct multiplication
        val outputGradients = outputErrors * learningRate
        val hiddenOutputsT = hiddenOutputs.transpose()
        val deltaWeightsHiddenOutput = hiddenOutputsT * outputGradients

        weightsHiddenOutput = weightsHiddenOutput + deltaWeightsHiddenOutput
        biasOutput = biasOutput + outputGradients

        // 2. Hidden Layer Adjustments
        val hiddenDerivative = hiddenOutputs.applySigmoidDerivative()
        val hiddenGradients = hiddenErrors.hadamard(hiddenDerivative) * learningRate
        val inputsT = inputs.transpose()
        val deltaWeightsInputHidden = inputsT * hiddenGradients

        weightsInputHidden = weightsInputHidden + deltaWeightsInputHidden
        biasHidden = biasHidden + hiddenGradients
    }
}
