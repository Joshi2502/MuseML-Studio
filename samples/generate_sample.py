import numpy as np
import soundfile as sf
import os

# Make sure we're in the correct place
os.makedirs("samples", exist_ok=True)

sr = 22050                     # sample rate
t = np.linspace(0, 1, int(sr)) # 1-second tone
y = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440 Hz = A4

sf.write("samples/example.wav", y, sr)
print("✅  example.wav created successfully in 'samples/'!")
