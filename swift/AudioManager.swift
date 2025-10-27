import AVFoundation

class AudioManager {
    let engine = AVAudioEngine()

    func start() {
        let input = engine.inputNode
        let format = input.inputFormat(forBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            // TODO: extract MFCC/Mel features and feed Core ML model
        }
        try? engine.start()
    }

    func stop() {
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
    }
}
