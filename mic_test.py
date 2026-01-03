import sounddevice as sd
import soundfile as sf
import numpy as np

SR = 48000
DURATION = 1

print("🎙️ Recording...")
audio = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype="float32", blocking=True)
sf.write("test.wav", np.squeeze(audio), SR)
print("✅ Saved test.wav")
