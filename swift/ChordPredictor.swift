import CoreML

class ChordPredictor {
    private let model = try! MuseML(configuration: MLModelConfiguration())

    func predict(from features: MLMultiArray) -> String {
        guard let result = try? model.prediction(audio_input: features) else { return "Error" }
        return result.chord_label
    }
}
