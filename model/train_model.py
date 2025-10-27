import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np, json
from dsp.feature_extraction import extract_features

class ChordDataset(Dataset):
    def __init__(self, data_json):
        with open(data_json) as f:
            self.samples = json.load(f)
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        entry = self.samples[idx]
        X = extract_features(entry["file"])
        y = entry["label_idx"]
        return torch.tensor(X), torch.tensor(y)

class MuseMLModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

if __name__ == "__main__":
    dataset = ChordDataset("samples/chords.json")
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    sample_X, _ = dataset[0]
    model = MuseMLModel(input_dim=sample_X.shape[1], hidden_dim=64, num_classes=12)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        for X, y in loader:
            out = model(X)
            loss = criterion(out, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

    torch.save(model.state_dict(), "MuseMLModel.pth")
