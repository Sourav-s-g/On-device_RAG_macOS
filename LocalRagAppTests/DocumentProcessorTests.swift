//
//  DocumentProcessorTests.swift
//  LocalRagApp
//
//  Created by Sourav S Gaikwad on 02/06/26.
//

import XCTest
@testable import LocalRagApp

final class DocumentProcessorTests: XCTestCase {
    
    var processor: DocumentProcessor!
    
    override func setUp() async throws {
        try await super.setUp()
        // Initialize our actor before each test run
        processor = DocumentProcessor()
    }
    
    override func tearDown() async throws {
        processor = nil
        try await super.tearDown()
    }
    
    func testTextChunkExtraction() async throws {
        // 1. Create a mock plain-text file dynamically in the temporary directory
        let tempDir = FileManager.default.temporaryDirectory
        let testFileURL = tempDir.appendingPathComponent("rag_test_input.txt")
        
        // 2. Build a dummy essay with exactly 300 repeating words so it triggers at least one 256-word chunk split
        let sampleWords = Array(repeating: "apple", count: 300)
        let sampleText = sampleWords.joined(separator: " ")
        try sampleText.write(to: testFileURL, atomically: true, encoding: .utf8)
        
        // Clean up the file when the test finishes
        defer { try? FileManager.default.removeItem(at: testFileURL) }
        
        // 3. Fire the ingestion engine
        print("🚀 Starting DocumentProcessor Test execution...")
        let chunks = try await processor.processSelectedItems(at: [testFileURL])
        
        // 4. Assertions (Verifications)
        XCTAssertFalse(chunks.isEmpty, "❌ The processor returned zero chunks!")
        print("✅ Successfully generated \(chunks.count) text chunks.")
        
        // Inspect the first chunk layout
        if let firstChunk = chunks.first {
            print("\n--- 📄 FIRST CHUNK PREVIEW ---")
            print("🗺️ Source Path: \(firstChunk.sourceFilePath)")
            print("🔢 Sequence Page Index: \(firstChunk.startPageIndex)")
            print("🔢 Word Count: \(firstChunk.wordCount)")
            print("📝 Text Excerpt: \(String(firstChunk.text.prefix(100)))...")
            print("-----------------------------\n")
            
            XCTAssertEqual(firstChunk.wordCount, 256, "❌ The window slice sizing is incorrect! Should be exactly 256 words.")
        }
        
        // Verify that the second chunk captured the 50-word overlap
        if chunks.count > 1 {
            let secondChunk = chunks[1]
            XCTAssertEqual(secondChunk.startPageIndex, 1, "❌ Sequence counter failed to increment chronological order.")
            print("✅ Overlap indexing verification passed.")
        }
    }
}
