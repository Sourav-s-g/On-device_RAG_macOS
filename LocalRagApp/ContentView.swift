import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var coordinator: PipelineCoordinator
    @State private var showFileImporter = false
    @State private var userPrompt: String = ""
    
    init(documentProcessor: DocumentProcessor, embeddingEngine: EmbeddingEngine) {
        _coordinator = StateObject(wrappedValue: PipelineCoordinator(
            processor: documentProcessor,
            engine: embeddingEngine
        ))
    }
    
    var body: some View {
        NavigationSplitView {
            // SIDEBAR: Settings and File List
            List {
                Section("System Configuration") {
                    Picker("Model:", selection: $coordinator.config.activeModel) {
                        ForEach(ModelOption.allCases) { option in
                            Text(option.rawValue).tag(option)
                        }
                    }
                }
                
                Section("Added Files") {
                    if coordinator.addedFiles.isEmpty {
                        Text("No files added").font(.caption).foregroundColor(.secondary)
                    } else {
                        ForEach(coordinator.addedFiles, id: \.self) { fileName in
                            Label(fileName, systemImage: "doc.text")
                                .font(.footnote)
                        }
                    }
                    
                    Button(action: { showFileImporter = true }) {
                        Label("Add Files", systemImage: "plus.circle")
                    }
                    .padding(.top, 5)
                }
            }
            .listStyle(SidebarListStyle())
        } detail: {
            // MAIN AREA: Interaction
            VStack(spacing: 20) {
                Text("Local RAG Workspace")
                    .font(.title2).bold().padding(.top)
                
                // Prompt Input
                TextField("Ask a question about your docs...", text: $userPrompt)
                    .textFieldStyle(.roundedBorder)
                    .padding(.horizontal)
                
                // Main Action Button
                Button(action: {
                    Task {
                        await coordinator.runFullPipeline(userQuery: userPrompt)
                    }
                }) {
                    Text(coordinator.isProcessing ? "Processing..." : "Run Pipeline")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(coordinator.isProcessing || userPrompt.isEmpty || coordinator.addedFiles.isEmpty)
                .padding(.horizontal)
                
                // Status & Output Terminal
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Status: \(coordinator.statusMessage)")
                            .font(.system(.footnote, design: .monospaced))
                            .foregroundColor(.secondary)
                        
                        Divider()
                        
                        Text(coordinator.lastResponse.isEmpty ? "Response will appear here..." : coordinator.lastResponse)
                            .font(.body)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding()
                }
                .background(.thinMaterial)
                .cornerRadius(8)
                .padding()
            }
            .overlay {
                if coordinator.isProcessing {
                    ZStack {
                        Color.black.opacity(0.4).ignoresSafeArea()
                        VStack(spacing: 15) {
                            ProgressView().controlSize(.large)
                            Text(coordinator.statusMessage)
                                .foregroundColor(.white)
                                .padding()
                        }
                        .padding()
                        .background(.ultraThinMaterial)
                        .cornerRadius(15)
                    }
                }
            }
        }
        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: [.pdf, .plainText],
            allowsMultipleSelection: true
        ) { result in
            if case .success(let urls) = result {
                for url in urls {
                    coordinator.addFile(url: url)
                }
            }
        }
    }
}
