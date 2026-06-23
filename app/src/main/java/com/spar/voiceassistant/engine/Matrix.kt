package com.spar.voiceassistant.engine

import kotlin.math.exp

/**
 * 100% Scratch Pure Kotlin Math and Matrix Operations
 */
class Matrix(val rows: Int, val cols: Int, data: DoubleArray? = null) {
    var data: DoubleArray = data ?: DoubleArray(rows * cols)

    operator fun get(i: Int, j: Int): Double = data[i * cols + j]
    operator fun set(i: Int, j: Int, value: Double) {
        data[i * cols + j] = value
    }

    // Matrix Multiplication (Dot Product)
    operator fun times(other: Matrix): Matrix {
        require(this.cols == other.rows) { "Multiplication mismatch: \${this.cols} != \${other.rows}" }
        val result = Matrix(this.rows, other.cols)
        for (i in 0 until this.rows) {
            for (j in 0 until other.cols) {
                var sum = 0.0
                for (k in 0 until this.cols) {
                    sum += this[i, k] * other[k, j]
                }
                result[i, j] = sum
            }
        }
        return result
    }

    // Scalar Multiplication
    operator fun times(scalar: Double): Matrix {
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            result.data[i] = this.data[i] * scalar
        }
        return result
    }

    // Element-wise Multiplication (Hadamard Product)
    fun hadamard(other: Matrix): Matrix {
        require(this.rows == other.rows && this.cols == other.cols) { "Hadamard mismatch" }
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            result.data[i] = this.data[i] * other.data[i]
        }
        return result
    }

    // Matrix Addition
    operator fun plus(other: Matrix): Matrix {
        require(this.rows == other.rows && this.cols == other.cols) { "Addition mismatch" }
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            result.data[i] = this.data[i] + other.data[i]
        }
        return result
    }

    // Matrix Subtraction
    operator fun minus(other: Matrix): Matrix {
        require(this.rows == other.rows && this.cols == other.cols) { "Subtraction mismatch" }
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            result.data[i] = this.data[i] - other.data[i]
        }
        return result
    }

    // Transpose (Rows become Columns)
    fun transpose(): Matrix {
        val result = Matrix(this.cols, this.rows)
        for (i in 0 until this.rows) {
            for (j in 0 until this.cols) {
                result[j, i] = this[i, j]
            }
        }
        return result
    }

    // Activations
    fun applySigmoid(): Matrix {
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            result.data[i] = 1.0 / (1.0 + exp(-this.data[i]))
        }
        return result
    }

    fun applySigmoidDerivative(): Matrix {
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until data.size) {
            // Sigmoid derivative: sigmoid(x) * (1 - sigmoid(x))
            // Expects 'this' matrix to already be the sigmoid output
            result.data[i] = this.data[i] * (1.0 - this.data[i])
        }
        return result
    }

    fun applySoftmax(): Matrix {
        val result = Matrix(this.rows, this.cols)
        for (i in 0 until this.rows) {
            var maxVal = Double.NEGATIVE_INFINITY
            for (j in 0 until this.cols) {
                if (this[i, j] > maxVal) maxVal = this[i, j]
            }
            var sum = 0.0
            for (j in 0 until this.cols) {
                sum += exp(this[i, j] - maxVal)
            }
            for (j in 0 until this.cols) {
                result[i, j] = exp(this[i, j] - maxVal) / sum
            }
        }
        return result
    }
}
