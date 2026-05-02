//
//  analyzePhoto.swift
//  Plant Disease Detector
//
//  Created by Tyler Kaus on 4/4/26.
//

import UIKit
import CoreML
import Vision

// runs the model
struct photoAnalyzer {
    static func predict(image: UIImage) -> (finalResult: String, rawID: String) {
        var finalResult = "Analyzing..."
        var rawID = ""
        
        //loading model
        guard let model = try? VNCoreMLModel(for: model2_mnv2(configuration: MLModelConfiguration()).model)else{
            return ("Model failed to load", "")
        }
        
        let request = VNCoreMLRequest(model: model)
        
        guard let ciImage = CIImage(image: image) else {
            return ("Could not convert image", "")
        }
        
        let handler = VNImageRequestHandler(ciImage: ciImage)
        
        do {
            try handler.perform([request])
            
            if let results = request.results as? [VNClassificationObservation],
               let topResult = results.first{
                rawID = topResult.identifier
                let confidence = Int(topResult.confidence * 100)
                
                let parts = topResult.identifier.components(separatedBy: "___")
                let species = parts.first?.replacingOccurrences(of: "_", with: " ") ?? "Unkown"
                let disease = parts.last?.replacingOccurrences(of: "_", with: " ") ?? "Healthy"
                
                //reconstruct output for display
                finalResult = """
                    Species: \(species)
                    Disease: \(disease)
                    Accuracy: \(confidence)%
                    """
            }
        } catch{
            return("Error: \(error.localizedDescription)", "")
        }
        return(finalResult, rawID)
    }
}
