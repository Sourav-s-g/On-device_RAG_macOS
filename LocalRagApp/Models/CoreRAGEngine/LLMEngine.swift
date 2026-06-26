import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import HuggingFace
import Tokenizers // Required for the downloader and tokenizer macros

public actor LLMEngine {
    private var modelContainer: ModelContainer?
    private var loadedModelID: String?

    public func loadModel(modelID: String) async throws {
        guard loadedModelID != modelID else { return }
        
        print("Loading \(modelID)...")
        
        // 1. Define the configuration
        let configuration = ModelConfiguration(id: modelID)
        
        // 2. Load the container using the required explicit loaders
        // These macros resolve the necessary paths and protocols automatically.
        self.modelContainer = try await LLMModelFactory.shared.loadContainer(
            from: #hubDownloader(),
            using: #huggingFaceTokenizerLoader(),
            configuration: configuration
        )
        
        self.loadedModelID = modelID
    }

    public func generate(prompt: String) async throws -> String {
        guard let container = modelContainer else {
            throw NSError(domain: "LLMEngine", code: 0, userInfo: [NSLocalizedDescriptionKey: "Model not loaded"])
        }
        
        // 3. Prepare input and generate using the high-level stream API
        let input = try await container.prepare(input: UserInput(prompt: prompt))
        let stream = try await container.generate(
            input: input,
            parameters: GenerateParameters(maxTokens: 512)
        )
        
        var fullResponse = ""
        for await generation in stream {
            if case let .chunk(text) = generation {
                fullResponse += text
            }
        }
        
        return fullResponse
    }
}
