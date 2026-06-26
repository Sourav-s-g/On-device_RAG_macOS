//
//   VectorIndexStore.swift
//   LocalRagApp
//
//   Created by Sourav S Gaikwad on 04/06/26.
//

import Foundation
import Accelerate // 🚀 Essential for hardware-level SIMD vector matrix multiplication

/// A thread-safe actor responsible for local vector index persistence on disk
/// and executing hardware-accelerated similarity scans over embedded records.
public actor VectorIndexStore {
    
    // In-memory cache of your vector passports
    private var indexChunks: [EmbeddedChunk] = []
    
    // Clean local file system destination URL inside the app's sandboxed documents directory
    private let storageURL: URL
    
    public init() {
        let paths = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)
        self.storageURL = paths[0].appendingPathComponent("local_vector_index.json")
    }
    
    // MARK: - Persistence Engine
    
    /// Appends a newly computed collection of page vector chunks to the index and flushes them safely to disk.
    public func insert(chunks: [EmbeddedChunk]) async throws {
        self.indexChunks.append(contentsOf: chunks)
        try await saveIndexToDisk()
    }
    
    /// Loads the stored vector database back into memory from the Mac's local storage container.
    public func loadIndexFromDisk() throws {
        guard FileManager.default.fileExists(atPath: storageURL.path) else {
            print("ℹ️ VectorIndexStore: No existing local index database file detected. Starting fresh.")
            self.indexChunks = []
            return
        }
        
        let data = try Data(contentsOf: storageURL)
        let decodedChunks = try JSONDecoder().decode([EmbeddedChunk].self, from: data)
        self.indexChunks = decodedChunks
        print("💾 VectorIndexStore: Successfully hydrated \(decodedChunks.count) vectors directly from local disk.")
    }
    
    private func saveIndexToDisk() throws {
        let data = try JSONEncoder().encode(indexChunks)
        try data.write(to: storageURL, options: [.atomic, .completeFileProtection])
    }
    
    /// Empties the complete local store directory configuration safely.
    public func clearAllData() throws {
        self.indexChunks.removeAll()
        if FileManager.default.fileExists(atPath: storageURL.path) {
            try FileManager.default.removeItem(at: storageURL)
        }
        print("🗑️ VectorIndexStore: Local storage index completely wiped clean.")
    }
    
    public func getChunkCount() -> Int {
        return indexChunks.count
    }
    
    // MARK: - High-Performance Similarity Scan
    
    /// Structure representing a structural search result matched with its computed mathematical score weights.
    public struct SearchResult: Sendable, Identifiable {
        public var id: UUID { chunk.id }
        public let chunk: EmbeddedChunk
        public let similarityScore: Float
    }
    
    /// Performs a hardware-accelerated linear scan calculating the Cosine Similarity
    /// between a raw user query vector and every embedded record inside memory cache storage.
    public func searchSimilarity(for queryVector: [Float], topK: Int) -> [SearchResult] {
        guard !indexChunks.isEmpty, !queryVector.isEmpty else { return [] }
        
        // 1. Calculate the Euclidean norm (magnitude) of the query vector via Apple Accelerate SIMD
        let queryLength = Float(queryVector.count)
        var queryMagnitude: Float = 0.0
        vDSP_svesq(queryVector, 1, &queryMagnitude, vDSP_Length(queryLength))
        queryMagnitude = sqrt(queryMagnitude)
        
        guard queryMagnitude > 0 else { return [] }
        
        var matches: [SearchResult] = []
        matches.reserveCapacity(indexChunks.count)
        
        // 2. Linear Scan Execution Frame Loop
        for chunk in indexChunks {
            guard chunk.vector.count == queryVector.count else { continue }
            
            // Calculate Dot Product utilizing hardware SIMD assembly instructions
            var dotProduct: Float = 0.0
            vDSP_dotpr(queryVector, 1, chunk.vector, 1, &dotProduct, vDSP_Length(queryVector.count))
            
            // Calculate the document chunk vector's magnitude
            var chunkMagnitudeSq: Float = 0.0
            vDSP_svesq(chunk.vector, 1, &chunkMagnitudeSq, vDSP_Length(chunk.vector.count))
            let chunkMagnitude = sqrt(chunkMagnitudeSq)
            
            guard chunkMagnitude > 0 else { continue }
            
            // Cosine Similarity Formula: (A • B) / (||A|| * ||B||)
            let cosineSimilarity = dotProduct / (queryMagnitude * chunkMagnitude)
            
            matches.append(SearchResult(chunk: chunk, similarityScore: cosineSimilarity))
        }
        
        // 3. Sort descending by mathematical score weights and return the specified limit boundaries
        let sortedMatches = matches.sorted { $0.similarityScore > $1.similarityScore }
        return Array(sortedMatches.prefix(topK))
    }
}
