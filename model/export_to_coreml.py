import coremltools as ct
import torch
from train_model import MuseMLModel

model = MuseMLModel(input_dim=148, hidden_dim=64, num_classes=12)
model.load_state_dict(torch.load("MuseMLModel.pth"))
model.eval()

example_input = torch.rand(1, 100, 148)
traced = torch.jit.trace(model, example_input)

mlmodel = ct.convert(traced, inputs=[ct.TensorType(shape=example_input.shape)])
mlmodel.save("MuseML.mlmodel")
print("✅ Exported to MuseML.mlmodel")
