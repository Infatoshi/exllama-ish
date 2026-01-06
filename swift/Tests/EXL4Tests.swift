import XCTest
@testable import EXL4

final class EXL4Tests: XCTestCase {

    func testQuantizationRoundtrip() throws {
        let metal = try EXL4Metal()

        // Create random weights
        let rows = 64
        let cols = 128
        var weights = [Float](repeating: 0, count: rows * cols)
        for i in 0..<weights.count {
            weights[i] = Float.random(in: -1.0...1.0) * EXL4Constants.codebookScale
        }

        // Pack to 4-bit
        guard let packed = Packed4BitBuffer.pack(weights: weights, rows: rows, cols: cols, metal: metal) else {
            XCTFail("Failed to pack weights")
            return
        }

        XCTAssertEqual(packed.rows, rows)
        XCTAssertEqual(packed.cols, cols)

        // Dequantize
        let unpacked = packed.dequantize()
        XCTAssertEqual(unpacked.count, weights.count)

        // Check error is reasonable for 4-bit quantization
        var totalError: Float = 0
        for i in 0..<weights.count {
            totalError += abs(weights[i] - unpacked[i])
        }
        let meanError = totalError / Float(weights.count)
        print("Mean quantization error: \(meanError)")
        XCTAssertLessThan(meanError, 0.2, "Quantization error too high")
    }

    func testFloat16Conversion() throws {
        let metal = try EXL4Metal()

        let testValues: [Float] = [0, 1, -1, 0.5, -0.5, 3.14159, -2.71828]

        guard let buffer = Float16Buffer.from(floats: testValues, metal: metal) else {
            XCTFail("Failed to create Float16Buffer")
            return
        }

        let recovered = buffer.toFloats()
        XCTAssertEqual(recovered.count, testValues.count)

        for (original, recovered) in zip(testValues, recovered) {
            // Allow some precision loss for float16
            XCTAssertEqual(original, recovered, accuracy: 0.01)
        }
    }

    func testEXL4Constants() {
        XCTAssertEqual(EXL4Constants.codebookScale, 1.24371088, accuracy: 0.0001)
        XCTAssertEqual(EXL4Constants.dequantScale, 0.08291406, accuracy: 0.0001)
    }
}
