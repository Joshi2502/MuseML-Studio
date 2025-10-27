import librosa, numpy as np

def extract_features(file_path, n_mfcc=20, n_mels=128):
    """Extract combined Mel-spectrogram and MFCC features."""
    y, sr = librosa.load(file_path, sr=None)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel_spec)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc)
    # concatenate along feature dimension
    combined = np.vstack([log_mel, mfcc])
    return combined.T.astype(np.float32)
