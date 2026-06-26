//
//  AppConfig.swift
//  LocalRagApp
//
//  Created by Sourav S Gaikwad on 05/06/26.
//

import Foundation

// Replace the old Orchestrator with this simple config
public enum ModelOption: String, CaseIterable, Identifiable {
    case llama3_8b = "Llama-3-8B"
    public var id: String { self.rawValue }
    public var modelID: String { "mlx-community/Meta-Llama-3-8B-Instruct-4bit" }
}

public struct AppConfiguration {
    public var activeModel: ModelOption = .llama3_8b
}
