//
//   DocumentProcessor.swift
//   LocalRagApp
//
//   Created by Sourav S Gaikwad on 04/06/26.
//

import Foundation
import AppKit
import PDFKit
import UniformTypeIdentifiers

/// A thread-safe, isolated background actor responsible for high-performance file parsing,
/// cross-page semantic stitching, and dynamic integer-based file registration.
public actor DocumentProcessor {
    
    // Core parameters for semantic boundary buffer management
    private let overlapWordCount: Int = 50
    private let plainTextExtensions = ["txt", "md", "markdown", "swift", "json", "py"]
    
    /// Dynamic relational lookup database mapping lean integers to human-readable filenames.
    private var fileRegistry: [Int: String] = [:]
    
    public init() {}
    
    /// Struct representing a securely compiled page frame, stuffed with metadata passports and cross-page text padding.
    public struct StitchedPageTask: Sendable, Identifiable {
        public let id = UUID()
        public let fileId: Int
        public let pageNumber: Int
        public let text: String
    }
    
    /// Public read-access exposure layer allowing the UI to resolve integer IDs back to file labels.
    public func getFileName(for id: Int) -> String? {
        return fileRegistry[id]
    }
    
    /// Public read-access exposure layer allowing the UI to inspect the current registry mapping status.
    public func getCurrentRegistry() -> [Int: String] {
        return fileRegistry
    }
    
    /// Master selection panel allowing multiple folders and individual files simultaneously.
    @MainActor
    public func selectLocalItems() -> [URL]? {
        let openPanel = NSOpenPanel()
        openPanel.title = "Select Files or Folders for Knowledge Base"
        openPanel.showsHiddenFiles = false
        openPanel.canChooseFiles = true
        openPanel.canChooseDirectories = true
        openPanel.allowsMultipleSelection = true
        
        var types: [UTType] = [.text, .plainText, .sourceCode, .json, .pdf, .rtf]
        if let docxType = UTType(filenameExtension: "docx") { types.append(docxType) }
        if let pagesType = UTType(filenameExtension: "pages") { types.append(pagesType) }
        openPanel.allowedContentTypes = types
        
        return openPanel.runModal() == .OK ? openPanel.urls : nil
    }
    
    /// Master orchestration entry point. Dynamically registers files, flattens deep directory structures,
    /// executes cross-page overlap stitching, and returns a unified collection of citable processing tasks.
    public func compileStitchedTasks(from urls: [URL]) async throws -> [StitchedPageTask] {
        // 1. Reset and flush workspace state boundaries
        fileRegistry.removeAll()
        
        // 2. Deep-crawl directory paths sequentially to resolve raw immutable file pointers
        var targetFiles: [URL] = []
        for url in urls {
            guard url.startAccessingSecurityScopedResource() else { continue }
            
            var isDirectory = false
            if let resourceValues = try? url.resourceValues(forKeys: [.isDirectoryKey]),
               resourceValues.isDirectory == true {
                isDirectory = true
            }
            
            if isDirectory {
                url.stopAccessingSecurityScopedResource()
                let discovered = discoverFilesRecursively(in: url)
                targetFiles.append(contentsOf: discovered)
            } else {
                targetFiles.append(url)
                // Keep security resource open for processing, deferred release handling follows downstream
            }
        }
        
        // Remove duplicate URLs if any exist across selection bounds
        let uniqueTargetFiles = Array(Set(targetFiles)).sorted(by: { $0.path < $1.path })
        
        // 3. Dynamic Registry Generation Phase
        for (index, fileURL) in uniqueTargetFiles.enumerated() {
            fileRegistry[index] = fileURL.lastPathComponent
        }
        
        var globalTasksPool: [StitchedPageTask] = []
        
        // 4. Single-Pass Sequential Structural Harvesting Phase
        for (assignedId, fileURL) in uniqueTargetFiles.enumerated() {
            // Ensure security access remains valid if not already claimed by folder operations
            _ = fileURL.startAccessingSecurityScopedResource()
            
            let fileExtension = fileURL.pathExtension.lowercased()
            var rawPagesCaptured: [String] = []
            
            if fileExtension == "pdf", let pdfDoc = PDFDocument(url: fileURL) {
                for pageIdx in 0..<pdfDoc.pageCount {
                    if let pageText = pdfDoc.page(at: pageIdx)?.string {
                        rawPagesCaptured.append(pageText)
                    }
                }
            } else if plainTextExtensions.contains(fileExtension) {
                // Plain-text asset treatment: read full content as a singular logical page framework block
                if let rawString = try? String(contentsOf: fileURL, encoding: .utf8) {
                    rawPagesCaptured.append(rawString)
                }
            } else {
                // Binary structured office container routing fallback
                if let richString = try? harvestRichTextDocument(at: fileURL) {
                    rawPagesCaptured.append(richString)
                }
            }
            
            fileURL.stopAccessingSecurityScopedResource()
            
            // 5. Inject Cross-Page Overlap Stitching over the target collection boundaries
            let stitchedFileTasks = applyCrossPageStitching(
                to: rawPagesCaptured,
                assignedFileId: assignedId
            )
            globalTasksPool.append(contentsOf: stitchedFileTasks)
        }
        
        return globalTasksPool
    }
    
    // MARK: - Internal Engineering Workers
    
    /// Synchronous internal folder crawler to eliminate unnecessary actor hops and suspension latencies.
    private func discoverFilesRecursively(in folderURL: URL) -> [URL] {
        guard folderURL.startAccessingSecurityScopedResource() else { return [] }
        defer { folderURL.stopAccessingSecurityScopedResource() }
        
        let fileManager = FileManager.default
        let keys: [URLResourceKey] = [.isRegularFileKey]
        
        guard let enumerator = fileManager.enumerator(
            at: folderURL,
            includingPropertiesForKeys: keys,
            options: [.skipsHiddenFiles]
        ) else { return [] }
        
        var discoveredURLs: [URL] = []
        let combinedValidExtensions = plainTextExtensions + ["pdf", "docx", "pages"]
        
        for case let fileURL as URL in enumerator {
            guard let resourceValues = try? fileURL.resourceValues(forKeys: Set(keys)),
                  let isFile = resourceValues.isRegularFile, isFile else { continue }
            
            if combinedValidExtensions.contains(fileURL.pathExtension.lowercased()) {
                discoveredURLs.append(fileURL)
            }
        }
        return discoveredURLs
    }
    
    /// Container parser extracting raw sequences from legacy binary formats (Word / Apple Pages).
    private func harvestRichTextDocument(at url: URL) throws -> String {
        let fileExtension = url.pathExtension.lowercased()
        let options: [NSAttributedString.DocumentReadingOptionKey: Any] = [
            .documentType: fileExtension == "docx" ? NSAttributedString.DocumentType.officeOpenXML : NSAttributedString.DocumentType.rtfd
        ]
        
        guard let attributedString = try? NSAttributedString(url: url, options: options, documentAttributes: nil) else {
            throw NSError(domain: "DocumentProcessor", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed rich binary data extraction framework."])
        }
        return attributedString.string
    }
    
    /// Injects sliding context words across text pages array boundaries to preserve semantic consistency.
    private func applyCrossPageStitching(to pages: [String], assignedFileId: Int) -> [StitchedPageTask] {
        guard !pages.isEmpty else { return [] }
        var compiledTasks: [StitchedPageTask] = []
        
        // Pre-tokenize pages into parsed word vectors to allow clean sliding margins slicing operations
        let tokenizedPages: [[String]] = pages.map { pageText in
            pageText.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
        }
        
        for currentIndex in 0..<tokenizedPages.count {
            var prefixBuffer: [String] = []
            var suffixBuffer: [String] = []
            
            // 1. Grab trailing word tokens from previous index page bounds if they exist
            if currentIndex > 0 {
                let previousPageTokens = tokenizedPages[currentIndex - 1]
                let sliceStart = max(0, previousPageTokens.count - overlapWordCount)
                prefixBuffer = Array(previousPageTokens[sliceStart..<previousPageTokens.count])
            }
            
            // 2. Grab leading word tokens from subsequent index page bounds if they exist
            if currentIndex < (tokenizedPages.count - 1) {
                let nextPageTokens = tokenizedPages[currentIndex + 1]
                let sliceEnd = min(overlapWordCount, nextPageTokens.count)
                suffixBuffer = Array(nextPageTokens[0..<sliceEnd])
            }
            
            // 3. Weld structural buffers together alongside the primary center body text data frame
            let completeWordCluster = prefixBuffer + tokenizedPages[currentIndex] + suffixBuffer
            let unifiedStitchedText = completeWordCluster.joined(separator: " ")
            
            // Chronological tracking metadata parameters locked securely inside the passport
            compiledTasks.append(
                StitchedPageTask(
                    fileId: assignedFileId,
                    pageNumber: currentIndex + 1, // Store as human-readable 1-based page index system
                    text: unifiedStitchedText
                )
            )
        }
        
        return compiledTasks
    }
}
