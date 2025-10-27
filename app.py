import streamlit as st
import numpy as np
import torch
import librosa
import matplotlib.pyplot as plt
from dsp.feature_extraction import extract_features
from model.train_model import MuseMLModel

LABELS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

@st.cache_resource
def load_model():
    sample = torch.rand(1, 100, 148)
    model = MuseMLModel(input_dim=sample.shape[2], hidden_dim=64, num_classes=len(LABELS))
    model.load_state_dict(torch.load("model/MuseMLModel.pth", map_location=torch.device("cpu")))
    model.eval()
    return model

model = load_model()

st.set_page_config(page_title="MuseML Studio", layout="wide")
st.title("🎶 MuseML Studio — AI Music Co-Creator")
st.markdown("Upload an audio file and MuseML will predict the **next chord** and display confidence levels!")

uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"])

if uploaded_file:
    st.audio(uploaded_file)
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    features = extract_features("temp.wav")
    X = torch.tensor(features).unsqueeze(0)

    with torch.no_grad():
        out = model(X)
        probs = torch.softmax(out, dim=1).numpy()[0]
        pred_idx = np.argmax(probs)
        predicted_chord = LABELS[pred_idx]

    st.subheader(f"🎸 Predicted Chord: **{predicted_chord}**")

    fig, ax = plt.subplots()
    ax.bar(LABELS, probs)
    ax.set_xlabel("Chord")
    ax.set_ylabel("Confidence")
    st.pyplot(fig)
else:
    st.info("👆 Upload a .wav file to get started.")
