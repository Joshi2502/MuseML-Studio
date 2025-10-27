import torch, json
from dsp.feature_extraction import extract_features
from model.train_model import MuseMLModel


LABELS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def predict(file_path):
    X = extract_features(file_path)
    model = MuseMLModel(input_dim=X.shape[1], hidden_dim=64, num_classes=len(LABELS))
    model.load_state_dict(torch.load("MuseMLModel.pth"))
    model.eval()

    with torch.no_grad():
        out = model(torch.tensor(X).unsqueeze(0))
        pred = out.argmax(dim=1).item()
    print(f"Predicted next chord: {LABELS[pred]}")

if __name__ == "__main__":
    predict("samples/example.wav")
