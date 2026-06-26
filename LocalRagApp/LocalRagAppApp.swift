//
//   LocalRagAppApp.swift
//   LocalRagApp
//
//   Created by Sourav S Gaikwad on 04/06/26.
//

import SwiftUI

@main
struct LocalRagAppApp: App {
    // 1. Long-lived single initialization instances for both background actors
    private let documentProcessor = DocumentProcessor()
    private let embeddingEngine = EmbeddingEngine()
    
    var body: some Scene {
        WindowGroup {
            // 2. Inject structural actor pointers down to the primary frame view layout
            ContentView(
                documentProcessor: documentProcessor,
                embeddingEngine: embeddingEngine
            )
            .task {
                // 3. Locate and ingest the plain text WordPiece asset from target app bundle
                guard let vocabURL = Bundle.main.url(forResource: "vocab", withExtension: "txt") else {
                    print("❌ Error: vocab.txt is missing from the Xcode target bundle.")
                    return
                }
                
                do {
                    try await embeddingEngine.loadVocabulary(from: vocabURL)
                    print("🚀 RAG System Setup Complete: Vocabulary fully loaded into actor state.")
                } catch {
                    print("❌ App Setup Failure: \(error.localizedDescription)")
                }
            }
        }
    }
}
