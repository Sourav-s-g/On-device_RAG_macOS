import Foundation
import MLXLLM
import MLXLMCommon
import MLXHuggingFace

@MainActor
public class PipelineCoordinator: ObservableObject {
    private let processor: DocumentProcessor
    private let engine: EmbeddingEngine
    private let index = VectorIndexStore()
    private let llmEngine = LLMEngine()
    
    @Published public var config = AppConfiguration()
    @Published public var statusMessage: String = "System Ready."
    @Published public var isProcessing: Bool = false
    @Published public var lastResponse: String = ""
    @Published public var addedFiles: [String] = []
    
    public init(processor: DocumentProcessor, engine: EmbeddingEngine) {
        self.processor = processor
        self.engine = engine
    }
    
    /// Entry point for the RAG pipeline
    public func runFullPipeline(userQuery: String) async {
        guard !userQuery.isEmpty else { return }
        
        isProcessing = true
        statusMessage = "Searching documents..."
        
        // 1. Retrieve context
        let searchResults = await search(query: userQuery)
        let context = searchResults.map { $0.chunk.rawText }.joined(separator: "\n\n")
        
        if context.isEmpty {
            self.lastResponse = "No relevant information found in your documents."
            self.statusMessage = "Ready."
            self.isProcessing = false
            return
        }
        
        // 2. Load model & Generate
        do {
            statusMessage = "Loading model weights..."
            try await llmEngine.loadModel(modelID: config.activeModel.modelID)
            
            statusMessage = "Generating grounded response..."
            let prompt = buildPrompt(question: userQuery, context: context)
            
            // Execute generation
            self.lastResponse = try await llmEngine.generate(prompt: prompt)
            self.statusMessage = "✅ Response generated."
        } catch {
            self.lastResponse = "Error: \(error.localizedDescription)"
            self.statusMessage = "❌ Generation failed."
        }
        
        isProcessing = false
    }
    
    /// Performs vector similarity search via the actor
    public func search(query: String) async -> [VectorIndexStore.SearchResult] {
        guard let queryVector = try? await engine.embedQuery(query) else { return [] }
        return await index.searchSimilarity(for: queryVector, topK: 3)
    }
    
    /// Adds a file to the UI tracking list
    public func addFile(url: URL) {
        if !addedFiles.contains(url.lastPathComponent) {
            addedFiles.append(url.lastPathComponent)
        }
        // Note: Call your document processing/indexing logic here
    }

    /// Constructs the system prompt for the LLM
    public func buildPrompt(question: String, context: String) -> String {
        return """
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are an AI assistant. You have access to specific document context about Sourav S. Gaikwad.
        
        INSTRUCTIONS:
        1. If the user's question relates to the document, use the context provided below to answer.
        2. If the user's question is a general greeting or casual conversation, respond politely as a helpful assistant.
        3. If the user asks a question unrelated to the document or general conversation, state that you don't have information on that.

        Context:
        \(context)
        
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        Question: \(question)
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """
    } 
}
