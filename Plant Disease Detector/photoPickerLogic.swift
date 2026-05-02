//
//  photoPickerLogic.swift
//  Plant Disease Detector
//
//  Created by Tyler Kaus on 3/25/26.
//

import SwiftUI
import PhotosUI

struct AIAnalyzerView: View {
    @State private var selectedItem: PhotosPickerItem?
    @State private var previewImage: UIImage?
    @State private var isAnalyzing = false
    @State private var resultText = "Ready to analyze"
    @State private var showCamera = false
    @State private var exampleImages: [UIImage] = []
   
    //GUI
    var body: some View {
        ZStack{
            Color.blue.opacity(0.7).ignoresSafeArea()
            VStack(spacing:25){
                ZStack{
                    RoundedRectangle(cornerRadius: 15).fill(Color.white).frame(height:350)
                    
                    if let image = previewImage {
                        Image(uiImage: image).resizable().scaledToFit().padding().frame(height:350).clipped()
                    }else{
                        ContentUnavailableView("No Photo Selected", systemImage: "photo.badge.plus")
                    }
                }
                .padding(.horizontal)
                
                // model results display
                GroupBox{
                    HStack{
                        if isAnalyzing{
                            ProgressView().padding(.trailing, 5)
                        }
                        Text(resultText)
                            .font(.body)
                            .multilineTextAlignment(.center)
                            .lineLimit(nil)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity)
                            .padding()
                    }
                    .frame(maxWidth: .infinity)
                }
                .padding(.horizontal)
                
                //show example images
                if !exampleImages.isEmpty{
                    Text("Example Cases:").font(.caption).foregroundStyle(.white)
                    
                    HStack(spacing: 10) {
                        ForEach(0..<exampleImages.count, id: \.self){ index in
                            Image(uiImage: exampleImages[index])
                                .resizable().scaledToFill().frame(width: 80, height: 80).clipShape(RoundedRectangle(cornerRadius: 10))
                        }
                    }
                }
                
                Spacer()
                
                // action buttons
                VStack(spacing:15){
                    // trigger; only enabled if an image exists
                    Button(action: runInference){
                        Text(isAnalyzing ? "Processing...":"Run AI Analysis")
                            .font(.headline)
                            .foregroundStyle(.black)
                            .frame(maxWidth: .infinity)
                            .padding()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(previewImage == nil || isAnalyzing)
                    .tint(.white)
                    
                    // camera and photo buttons
                    HStack(spacing: 20){
                        Button(action: {showCamera = true}){
                            Label("Camera", systemImage: "camera")
                        }
                        PhotosPicker(selection: $selectedItem, matching: .images){
                            Label("Gallery", systemImage: "photo.stack")
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.white)
                }
                .padding()
            }
        }
        // to load images from library
        .onChange(of: selectedItem){_, newItem in Task {
            if let data = try? await newItem?.loadTransferable(type: Data.self),
               let image = UIImage(data: data) {
                await MainActor.run {
                    self.previewImage = image
                    self.resultText = "Photo loaded. Tap 'Run' to analyze."
                }
            }
        }}
        // calls camera logic function
        .sheet(isPresented: $showCamera){
            CameraView(image: $previewImage).ignoresSafeArea()
        }
    }
    
    // retrieve example images
    func loadExamples (for diseaseName: String) -> [UIImage]{
        
        var images = [UIImage]()
        
        guard let folderURL = Bundle.main.url(forResource: diseaseName, withExtension: nil, subdirectory: "Example_Photos") else {
            print("DEBUG: Folder not found")
            return []
        }
        
        do {
            let items = try FileManager.default.contentsOfDirectory(at: folderURL, includingPropertiesForKeys: nil)
            
            let imageURLs = items.filter{ !$0.lastPathComponent.hasPrefix(".") }.prefix(3)
            
            for url in imageURLs {
                if let data = try? Data(contentsOf: url), let img = UIImage(data: data){
                    images.append(img)
                }
            }
        }catch{
            print("DEBUG: Error accessing images")
        }
        return images
    }
    
    // calls function to run the model
    func runInference() {
        guard let image = previewImage else {return}
        isAnalyzing = true
        resultText = "Analyzing..."
        
        DispatchQueue.global(qos: .userInitiated).async{
            let results = photoAnalyzer.predict(image: image)
            
            DispatchQueue.main.async{
                self.resultText = results.finalResult
                self.isAnalyzing = false
                self.exampleImages = self.loadExamples(for: results.rawID)
            }
        }
}
}
