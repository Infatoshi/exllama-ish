// EXL4 - Efficient 4-bit Quantized LLM Inference for Apple Silicon
// Swift bindings for Metal kernels

import Foundation
import Metal
import MetalPerformanceShaders

/// EXL4 quantization constants
public enum EXL4Constants {
    public static let codebookScale: Float = 1.24371088
    public static let dequantScale: Float = 0.08291406  // (1/15) * codebookScale
}

/// Error types for EXL4 operations
public enum EXL4Error: Error {
    case metalDeviceNotFound
    case shaderNotFound(String)
    case pipelineCreationFailed(String)
    case bufferCreationFailed
    case commandEncodingFailed
}

/// Manages Metal device and compiled compute pipelines
public class EXL4Metal {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let library: MTLLibrary

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw EXL4Error.metalDeviceNotFound
        }
        self.device = device

        guard let commandQueue = device.makeCommandQueue() else {
            throw EXL4Error.metalDeviceNotFound
        }
        self.commandQueue = commandQueue

        // Load Metal library from bundle resources
        var shaderSource = ""

        // Load common header
        if let headerURL = Bundle.module.url(forResource: "exl4_common", withExtension: "h") {
            shaderSource += try String(contentsOf: headerURL, encoding: .utf8) + "\n"
        }

        // Load all Metal shader files
        let shaderNames = ["exl4_gemv", "exl4_norm", "exl4_hadamard", "exl4_rope", "exl4_attention"]
        for name in shaderNames {
            if let shaderURL = Bundle.module.url(forResource: name, withExtension: "metal") {
                shaderSource += try String(contentsOf: shaderURL, encoding: .utf8) + "\n"
            }
        }

        if shaderSource.isEmpty {
            // Fallback: try to load from default library
            guard let library = device.makeDefaultLibrary() else {
                throw EXL4Error.shaderNotFound("No shader sources found")
            }
            self.library = library
        } else {
            // Compile shaders at runtime
            self.library = try device.makeLibrary(source: shaderSource, options: nil)
        }
    }

    /// Get or create a compute pipeline for a kernel
    public func getPipeline(named name: String) throws -> MTLComputePipelineState {
        if let existing = pipelines[name] {
            return existing
        }

        guard let function = library.makeFunction(name: name) else {
            throw EXL4Error.shaderNotFound(name)
        }

        let pipeline = try device.makeComputePipelineState(function: function)
        pipelines[name] = pipeline
        return pipeline
    }

    /// Create a buffer with data
    public func makeBuffer<T>(_ data: [T], label: String? = nil) -> MTLBuffer? {
        let buffer = device.makeBuffer(bytes: data, length: data.count * MemoryLayout<T>.stride, options: .storageModeShared)
        buffer?.label = label
        return buffer
    }

    /// Create an empty buffer
    public func makeBuffer(length: Int, label: String? = nil) -> MTLBuffer? {
        let buffer = device.makeBuffer(length: length, options: .storageModeShared)
        buffer?.label = label
        return buffer
    }
}

/// Half-precision floating point buffer wrapper
public struct Float16Buffer {
    public let buffer: MTLBuffer
    public let count: Int

    public init(buffer: MTLBuffer, count: Int) {
        self.buffer = buffer
        self.count = count
    }

    /// Convert from Float32 array
    public static func from(floats: [Float], metal: EXL4Metal) -> Float16Buffer? {
        // Convert to half precision
        var halfs = [UInt16](repeating: 0, count: floats.count)
        for i in 0..<floats.count {
            halfs[i] = floatToHalf(floats[i])
        }
        guard let buffer = metal.makeBuffer(halfs) else { return nil }
        return Float16Buffer(buffer: buffer, count: floats.count)
    }

    /// Convert to Float32 array
    public func toFloats() -> [Float] {
        let ptr = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
        var floats = [Float](repeating: 0, count: count)
        for i in 0..<count {
            floats[i] = halfToFloat(ptr[i])
        }
        return floats
    }
}

/// Packed 4-bit quantized weights buffer
public struct Packed4BitBuffer {
    public let buffer: MTLBuffer
    public let rows: Int
    public let cols: Int  // Original unpacked columns

    public init(buffer: MTLBuffer, rows: Int, cols: Int) {
        self.buffer = buffer
        self.rows = rows
        self.cols = cols
    }

    /// Pack Float32 weights to 4-bit
    public static func pack(weights: [Float], rows: Int, cols: Int, metal: EXL4Metal) -> Packed4BitBuffer? {
        assert(cols % 8 == 0, "Columns must be divisible by 8")
        let packedCols = cols / 8

        var packed = [UInt32](repeating: 0, count: rows * packedCols)

        for row in 0..<rows {
            for packedCol in 0..<packedCols {
                var value: UInt32 = 0
                for i in 0..<8 {
                    let col = packedCol * 8 + i
                    let w = weights[row * cols + col]

                    // Quantize: scale to [-1, 1], then to [0, 15]
                    let scaled = w / EXL4Constants.codebookScale
                    let code = UInt32(max(0, min(15, Int((scaled + 1.0) * 7.5 + 0.5))))
                    value |= (code << (i * 4))
                }
                packed[row * packedCols + packedCol] = value
            }
        }

        guard let buffer = metal.makeBuffer(packed) else { return nil }
        return Packed4BitBuffer(buffer: buffer, rows: rows, cols: cols)
    }

    /// Dequantize to Float32
    public func dequantize() -> [Float] {
        let packedCols = cols / 8
        let ptr = buffer.contents().bindMemory(to: UInt32.self, capacity: rows * packedCols)

        var weights = [Float](repeating: 0, count: rows * cols)

        for row in 0..<rows {
            for packedCol in 0..<packedCols {
                let packed = ptr[row * packedCols + packedCol]
                for i in 0..<8 {
                    let col = packedCol * 8 + i
                    let code = (packed >> (i * 4)) & 0xF
                    // Dequantize: (code * 2 - 15) * dequantScale
                    let w = Float(Int(code) * 2 - 15) * EXL4Constants.dequantScale
                    weights[row * cols + col] = w
                }
            }
        }

        return weights
    }
}

/// RMS Normalization layer
public class RMSNorm {
    private let metal: EXL4Metal
    private let pipeline: MTLComputePipelineState
    public let weight: MTLBuffer
    public let hiddenSize: Int
    public let eps: Float

    public init(metal: EXL4Metal, hiddenSize: Int, eps: Float = 1e-6) throws {
        self.metal = metal
        self.hiddenSize = hiddenSize
        self.eps = eps

        self.pipeline = try metal.getPipeline(named: "rms_norm")

        // Initialize weight to ones
        var ones = [Float](repeating: 1.0, count: hiddenSize)
        guard let weight = metal.device.makeBuffer(bytes: &ones, length: hiddenSize * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            throw EXL4Error.bufferCreationFailed
        }
        self.weight = weight
    }

    public func forward(input: Float16Buffer, numRows: Int) throws -> Float16Buffer {
        guard let commandBuffer = metal.commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw EXL4Error.commandEncodingFailed
        }

        guard let outputBuffer = metal.makeBuffer(length: input.count * MemoryLayout<UInt16>.stride) else {
            throw EXL4Error.bufferCreationFailed
        }
        let output = Float16Buffer(buffer: outputBuffer, count: input.count)

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input.buffer, offset: 0, index: 0)
        encoder.setBuffer(weight, offset: 0, index: 1)
        encoder.setBuffer(output.buffer, offset: 0, index: 2)

        var params = (UInt32(hiddenSize), eps)
        encoder.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 3)

        let threadsPerGroup = MTLSize(width: 256, height: 1, depth: 1)
        let numGroups = MTLSize(width: numRows, height: 1, depth: 1)
        encoder.dispatchThreadgroups(numGroups, threadsPerThreadgroup: threadsPerGroup)

        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return output
    }
}

/// Quantized Linear layer (GEMV)
public class EXL4Linear {
    private let metal: EXL4Metal
    private let pipeline: MTLComputePipelineState
    public let inFeatures: Int
    public let outFeatures: Int
    public var weightQ: Packed4BitBuffer?

    public init(metal: EXL4Metal, inFeatures: Int, outFeatures: Int) throws {
        self.metal = metal
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures

        self.pipeline = try metal.getPipeline(named: "exl4_gemv_4bit")
    }

    public func loadWeights(_ weights: [Float]) {
        self.weightQ = Packed4BitBuffer.pack(weights: weights, rows: outFeatures, cols: inFeatures, metal: metal)
    }

    public func forward(input: Float16Buffer) throws -> Float16Buffer {
        guard let weightQ = weightQ else {
            throw EXL4Error.bufferCreationFailed
        }

        guard let commandBuffer = metal.commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw EXL4Error.commandEncodingFailed
        }

        guard let outputBuffer = metal.makeBuffer(length: outFeatures * MemoryLayout<UInt16>.stride) else {
            throw EXL4Error.bufferCreationFailed
        }
        let output = Float16Buffer(buffer: outputBuffer, count: outFeatures)

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input.buffer, offset: 0, index: 0)
        encoder.setBuffer(weightQ.buffer, offset: 0, index: 1)
        encoder.setBuffer(output.buffer, offset: 0, index: 2)

        var params = (UInt32(inFeatures), UInt32(outFeatures))
        encoder.setBytes(&params, length: MemoryLayout.size(ofValue: params), index: 3)

        let threadsPerGroup = MTLSize(width: 256, height: 1, depth: 1)
        let numGroups = MTLSize(width: outFeatures, height: 1, depth: 1)
        encoder.dispatchThreadgroups(numGroups, threadsPerThreadgroup: threadsPerGroup)

        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        return output
    }
}

// MARK: - Helper functions for Float16 conversion

private func floatToHalf(_ value: Float) -> UInt16 {
    // Simple bit manipulation for IEEE 754 float16 conversion
    let bits = value.bitPattern
    let sign = (bits >> 16) & 0x8000
    let exp = Int((bits >> 23) & 0xFF) - 127 + 15
    let frac = bits & 0x7FFFFF

    if exp <= 0 {
        // Subnormal or zero
        if exp < -10 {
            return UInt16(sign)
        }
        let m = (frac | 0x800000) >> (1 - exp + 13)
        return UInt16(sign | UInt32(m))
    } else if exp == 0xFF - 127 + 15 {
        // Inf or NaN
        if frac == 0 {
            return UInt16(sign | 0x7C00)  // Inf
        } else {
            return UInt16(sign | 0x7C00 | (frac >> 13))  // NaN
        }
    } else if exp > 30 {
        // Overflow to Inf
        return UInt16(sign | 0x7C00)
    }

    return UInt16(sign | UInt32(exp << 10) | (frac >> 13))
}

private func halfToFloat(_ value: UInt16) -> Float {
    let sign = UInt32(value & 0x8000) << 16
    let exp = (value >> 10) & 0x1F
    let frac = UInt32(value & 0x3FF)

    var result: UInt32

    if exp == 0 {
        if frac == 0 {
            // Zero
            result = sign
        } else {
            // Subnormal
            var e = -1
            var f = frac
            while (f & 0x400) == 0 {
                f <<= 1
                e -= 1
            }
            result = sign | UInt32((127 - 15 - e) << 23) | ((f & 0x3FF) << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        result = sign | 0x7F800000 | (frac << 13)
    } else {
        // Normalized
        result = sign | UInt32((Int(exp) + 127 - 15) << 23) | (frac << 13)
    }

    return Float(bitPattern: result)
}
