//
//   EmbeddingEngine.swift
//   LocalRagApp
//
//   Created by Sourav S Gaikwad on 04/06/26.
//

import Foundation
import CoreML
import NaturalLanguage

/// A thread-safe, ultra-high-performance service responsible for tokenizing raw text strings
/// using WordPiece greedy matching and executing vector embedding inference via Apple Silicon.
public actor EmbeddingEngine {
    
    private let maxSequenceLength = 256
    private let overlapSize = 32
    private var vocabulary: [String: Int32] = [:]
    
    // CoreML Model Reference Instance
    private var model: TextEmbeddingEngine?
    
    // Reusable NSNumbers to completely eliminate heap allocation cycles inside prediction passes
    private let zeroKey = NSNumber(value: 0)
    private let preallocatedDimensionKeys3D: [[NSNumber]]
    private let preallocatedDimensionKeys2D: [[NSNumber]]
    
    public init() {
        // 1. Generate multi-dimensional caches via a nonisolated static function to pass Swift 6 init rules
        let computedCaches = Self.generateIndexCache(dimensionSize: 384, placeholderKey: NSNumber(value: 0))
        self.preallocatedDimensionKeys3D = computedCaches.cache3D
        self.preallocatedDimensionKeys2D = computedCaches.cache2D
        
        // 2. Now that all synchronous properties are fully set up, the actor is complete.
        // We can safely enter our error handling catch block to establish the CoreML artifact pointer.
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            self.model = try TextEmbeddingEngine(configuration: config)
        } catch {
            print("❌ EmbeddingEngine: Failed to instantiate CoreML TextEmbeddingEngine wrapper. \(error.localizedDescription)")
        }
    }
    
    /// Static thread-isolated cache factory explicitly marked nonisolated
    /// so it can build underlying multi-array index keys safely before actor initialization finishes.
    private static func generateIndexCache(dimensionSize: Int, placeholderKey: NSNumber) -> (cache3D: [[NSNumber]], cache2D: [[NSNumber]]) {
        var cache3D: [[NSNumber]] = []
        var cache2D: [[NSNumber]] = []
        
        cache3D.reserveCapacity(dimensionSize)
        cache2D.reserveCapacity(dimensionSize)
        
        for i in 0..<dimensionSize {
            let nsIndex = NSNumber(value: i)
            cache3D.append([placeholderKey, placeholderKey, nsIndex])
            cache2D.append([placeholderKey, nsIndex])
        }
        
        return (cache3D, cache2D)
    }
    
    public func loadVocabulary(from url: URL) throws {
        guard url.startAccessingSecurityScopedResource() else {
            throw NSError(domain: "EmbeddingEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Sandbox denied vocabulary access."])
        }
        defer { url.stopAccessingSecurityScopedResource() }
        
        var newVocab: [String: Int32] = [:]
        let content = try String(contentsOf: url, encoding: .utf8)
        let lines = content.components(separatedBy: .newlines)
        
        for (index, line) in lines.enumerated() {
            let token = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !token.isEmpty {
                newVocab[token] = Int32(index)
            }
        }
        
        self.vocabulary = newVocab
        print("📥 Tokenizer: Loaded \(newVocab.count) unique semantic tokens into memory successfully.")
    }
    
    private func wordPieceTokenize(_ word: String) -> [Int32] {
        if let exactMatch = vocabulary[word] { return [exactMatch] }
        
        var fragments: [Int32] = []
        let chars = Array(word)
        var start = 0
        let unkID = vocabulary["[UNK]"] ?? 1
        
        while start < chars.count {
            var end = chars.count
            var curSubstrTokenID: Int32? = nil
            
            while start < end {
                var substr = String(chars[start..<end])
                if start > 0 {
                    substr = "##" + substr
                }
                
                if let id = vocabulary[substr] {
                    curSubstrTokenID = id
                    break
                }
                end -= 1
            }
            
            if let id = curSubstrTokenID {
                fragments.append(id)
                start = end
            } else {
                return [unkID]
            }
        }
        
        return fragments
    }
    
    public func embedQuery(_ query: String) async throws -> [Float] {
        // We treat the query as a "single page" text task
        let task = DocumentProcessor.StitchedPageTask(fileId: -1, pageNumber: -1, text: query)
        let chunks = try await processPageTask(task)
        return chunks.first?.vector ?? []
    }
    
    // MARK: - Modernized Micro-Batch Core Page Pipeline
    
    /// Processes a single isolated page task workspace frame. Tokenizes text content,
    /// slices text loops using localized sliding viewports, and stamps citations onto complete `EmbeddedChunk` structures.
    public func processPageTask(_ task: DocumentProcessor.StitchedPageTask) async throws -> [EmbeddedChunk] {
        guard let activeModel = model else {
            throw NSError(domain: "EmbeddingEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "CoreML execution engine unavailable."])
        }
        
        let strideStep = maxSequenceLength - overlapSize // 224 tokens stride
        
        // Localized structural containers to handle token and matching text mappings
        var pageTokenIDs: [Int32] = []
        var tokenToTextRanges: [Range<String.Index>] = []
        
        // 1. Single-pass token assembly and source boundary projection mapping
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = task.text.lowercased()
        
        tokenizer.enumerateTokens(in: task.text.startIndex..<task.text.endIndex) { tokenRange, _ in
            let rawWord = String(task.text[tokenRange]).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            guard !rawWord.isEmpty else { return true }
            
            let pieces = wordPieceTokenize(rawWord)
            for piece in pieces {
                pageTokenIDs.append(piece)
                tokenToTextRanges.append(tokenRange)
            }
            return true
        }
        
        guard !pageTokenIDs.isEmpty, tokenToTextRanges.count == pageTokenIDs.count else { return [] }
        
        var compiledPageChunks: [EmbeddedChunk] = []
        var bufferHeadIndex = 0
        
        // 2. Localized Sliding Viewport Processing Loop
        while bufferHeadIndex < pageTokenIDs.count {
            let endIndex = min(bufferHeadIndex + maxSequenceLength, pageTokenIDs.count)
            
            // Allocate MLMultiArray container for CoreML pipeline input frame ingestion
            let shape: [NSNumber] = [1, NSNumber(value: maxSequenceLength)]
            guard let tokenMultiArray = try? MLMultiArray(shape: shape, dataType: .int32) else {
                throw NSError(domain: "EmbeddingEngine", code: 2, userInfo: [NSLocalizedDescriptionKey: "Matrix multiarray buffer allocation error."])
            }
            
            // Populate buffer cleanly handling local indexing bounds offsets
            for i in 0..<maxSequenceLength {
                let targetKey = [zeroKey, NSNumber(value: i)]
                let globalIndex = bufferHeadIndex + i
                
                if globalIndex < endIndex {
                    let tokenValue = pageTokenIDs[globalIndex]
                    tokenMultiArray[targetKey] = NSNumber(value: tokenValue)
                } else {
                    tokenMultiArray[targetKey] = zeroKey // Zero pad trailing context margins
                }
            }
            
            // 3. Extract the clean text matching this specific token window safely
            let startTextIndex = tokenToTextRanges[bufferHeadIndex].lowerBound
            let endTextIndex = tokenToTextRanges[endIndex - 1].upperBound
            let rawSnippetString = String(task.text[startTextIndex..<endTextIndex])
            
            // 4. Execute CoreML prediction asynchronous tracking boundaries
            let modelInput = TextEmbeddingEngineInput(input_ids: tokenMultiArray)
            if let modelOutput = try? await activeModel.prediction(input: modelInput),
               let extractedVector = try? extractVector(from: modelOutput) {
                
                // Pack completed objects with their dynamic passports attached
                let completedChunk = EmbeddedChunk(
                    fileId: task.fileId,
                    pageNumber: task.pageNumber,
                    rawText: rawSnippetString,
                    vector: extractedVector
                )
                compiledPageChunks.append(completedChunk)
            }
            
            if endIndex == pageTokenIDs.count { break }
            bufferHeadIndex += strideStep
        }
        
        return compiledPageChunks
    }
    
    // MARK: - Shared Internal Helpers
    
    /// Safe extraction block designed to convert high-dimensional outputs into linear vector arrays.
    private func extractVector(from modelOutput: TextEmbeddingEngineOutput) throws -> [Float] {
        guard let featureValue = modelOutput.featureValue(for: "hidden_states"),
              let outputMultiArray = featureValue.multiArrayValue else {
            throw NSError(domain: "EmbeddingEngine", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to extract 'hidden_states' multi-array layer output mappings."])
        }
        
        var vectorResult: [Float] = []
        let shapeDimensions = outputMultiArray.shape
        
        switch shapeDimensions.count {
        case 3:
            let hiddenSize = shapeDimensions[2].intValue
            vectorResult.reserveCapacity(hiddenSize)
            for i in 0..<hiddenSize {
                let targetIndex = preallocatedDimensionKeys3D[i]
                vectorResult.append(outputMultiArray[targetIndex].floatValue)
            }
            
        case 2:
            let hiddenSize = shapeDimensions[1].intValue
            vectorResult.reserveCapacity(hiddenSize)
            for i in 0..<hiddenSize {
                let targetIndex = preallocatedDimensionKeys2D[i]
                vectorResult.append(outputMultiArray[targetIndex].floatValue)
            }
            
        default:
            let totalElements = outputMultiArray.count
            vectorResult.reserveCapacity(totalElements)
            for i in 0..<totalElements {
                let targetIndex = [NSNumber(value: i)]
                vectorResult.append(outputMultiArray[targetIndex].floatValue)
            }
        }
        
        return vectorResult
    }
}
