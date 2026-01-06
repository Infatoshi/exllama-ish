// Example: Basic EXL4 usage for iOS
//
// This example demonstrates how to use EXL4 for 4-bit quantized inference
// on iOS devices with Apple Silicon.

import EXL4

/// Example function showing basic EXL4 usage
func runExample() async throws {
    print("EXL4 iOS Example")
    print("================")

    // Initialize Metal context
    let metal = try EXL4Metal()
    print("✓ Metal device: \(metal.device.name)")

    // Create a quantized linear layer (4096 -> 4096)
    let linear = try EXL4Linear(metal: metal, inFeatures: 4096, outFeatures: 4096)
    print("✓ Created EXL4Linear layer")

    // Create random weights and quantize
    var weights = [Float](repeating: 0, count: 4096 * 4096)
    for i in 0..<weights.count {
        weights[i] = Float.random(in: -1...1) * EXL4Constants.codebookScale
    }
    linear.loadWeights(weights)
    print("✓ Loaded \(weights.count) weights (4-bit quantized)")

    // Memory comparison
    let fp16Size = Double(weights.count * 2) / (1024 * 1024)
    let q4Size = Double(weights.count) / 2 / (1024 * 1024)
    print("✓ Memory: \(String(format: "%.1f", fp16Size)) MB (fp16) → \(String(format: "%.1f", q4Size)) MB (4-bit)")

    // Create input (simulating hidden state)
    let input = [Float](repeating: 0.1, count: 4096)
    guard let inputBuffer = Float16Buffer.from(floats: input, metal: metal) else {
        throw EXL4Error.bufferCreationFailed
    }
    print("✓ Created input buffer")

    // Run forward pass
    let startTime = CFAbsoluteTimeGetCurrent()
    let output = try linear.forward(input: inputBuffer)
    let elapsed = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
    print("✓ Forward pass completed in \(String(format: "%.2f", elapsed)) ms")

    // Get output as Float32
    let outputFloats = output.toFloats()
    print("✓ Output shape: \(outputFloats.count)")
    print("✓ Output sample: \(outputFloats.prefix(5).map { String(format: "%.4f", $0) }.joined(separator: ", "))")
}

/// Example model configuration
struct ModelConfig {
    let hiddenSize: Int
    let intermediateSize: Int
    let numLayers: Int
    let numHeads: Int
    let headDim: Int
    let vocabSize: Int

    static let llama7B = ModelConfig(
        hiddenSize: 4096,
        intermediateSize: 11008,
        numLayers: 32,
        numHeads: 32,
        headDim: 128,
        vocabSize: 32000
    )

    static let qwen14B = ModelConfig(
        hiddenSize: 5120,
        intermediateSize: 13696,
        numLayers: 40,
        numHeads: 40,
        headDim: 128,
        vocabSize: 152064
    )

    /// Estimate memory usage in GB
    func estimateMemory() -> (fp16: Double, q4: Double) {
        let embedParams = vocabSize * hiddenSize
        let normParams = hiddenSize * 2 * numLayers

        // Attention params per layer
        let attnParams = (hiddenSize * hiddenSize * 4) * numLayers  // QKV + O

        // MLP params per layer
        let mlpParams = (hiddenSize * intermediateSize * 3) * numLayers  // gate, up, down

        let totalParams = embedParams + normParams + attnParams + mlpParams

        let fp16GB = Double(totalParams * 2) / pow(1024, 3)
        let q4GB = Double(embedParams * 2 + normParams * 2 + (attnParams + mlpParams) / 2) / pow(1024, 3)

        return (fp16GB, q4GB)
    }
}

/// Usage in an iOS app
/*
 // In your SwiftUI View or UIViewController:

 import EXL4

 class InferenceEngine {
     let metal: EXL4Metal
     var linear: EXL4Linear?

     init() throws {
         metal = try EXL4Metal()
     }

     func loadModel(weights: [Float], inFeatures: Int, outFeatures: Int) throws {
         linear = try EXL4Linear(metal: metal, inFeatures: inFeatures, outFeatures: outFeatures)
         linear?.loadWeights(weights)
     }

     func forward(input: [Float]) throws -> [Float] {
         guard let linear = linear,
               let inputBuffer = Float16Buffer.from(floats: input, metal: metal) else {
             throw EXL4Error.bufferCreationFailed
         }
         let output = try linear.forward(input: inputBuffer)
         return output.toFloats()
     }
 }
 */

// Print model size estimates
func printModelSizes() {
    print("\nModel Size Estimates:")
    print("---------------------")

    let llama = ModelConfig.llama7B
    let (fp16, q4) = llama.estimateMemory()
    print("Llama 7B: \(String(format: "%.2f", fp16)) GB (fp16) → \(String(format: "%.2f", q4)) GB (4-bit)")

    let qwen = ModelConfig.qwen14B
    let (fp16q, q4q) = qwen.estimateMemory()
    print("Qwen 14B: \(String(format: "%.2f", fp16q)) GB (fp16) → \(String(format: "%.2f", q4q)) GB (4-bit)")
}
