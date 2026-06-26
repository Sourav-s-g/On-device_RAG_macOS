//
//   EmbeddedChunk.swift
//   LocalRagApp
//
//   Created by Sourav S Gaikwad on 04/06/26.
//

import Foundation

/// A thread-safe, unified data structure that binds a high-dimensional vector
/// to its exact source document relational ID and raw stitched textual context.
public struct EmbeddedChunk: Sendable, Identifiable, Codable {
    public let id: UUID
    public let fileId: Int             // Lean integer mapping back to DocumentProcessor's fileRegistry
    public let pageNumber: Int         // The physical, human-readable page number (1-indexed)
    public let rawText: String         // The text snippet, including bleeding-edge overlap context
    public let vector: [Float]         // The 384-dimensional mathematical embedding array
    
    public init(id: UUID = UUID(), fileId: Int, pageNumber: Int, rawText: String, vector: [Float]) {
        self.id = id
        self.fileId = fileId
        self.pageNumber = pageNumber
        self.rawText = rawText
        self.vector = vector
    }
}
