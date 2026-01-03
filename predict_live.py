import numpy as np
import sounddevice as sd
import tensorflow as tf

try:
    from scipy.signal import resample_poly  # pip install scipy
except ImportError:
    resample_poly = None

# -----------------------
# Import model builder
# -----------------------
try:
    from model_defs import build_command_model
except Exception:
    from models import build_command_model


# =======================
# Weights
# =======================
CMD_WEIGHTS = "speech_command.weights.h5"

# =======================
# Labels (must match training order)
# =======================
LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

MODEL_TO_SIMPLE = {
    "Dhruv_go": "go",
    "Dhruv_down": "down",
    "Dhruv_left": "left",
    "Dhruv_right": "right",
}

# =======================
# Audio / preprocessing (MATCH two-stage)
# =======================
TARGET_SR = 48000
DURATION = 1.0

FRAME_LENGTH = 255
FRAME_STEP = 128

CMD_LEN = TARGET_SR  # 1 second at 48k

# =======================
# Thresholds / gates
# =======================
RMS_SILENCE_THRESHOLD = 0.01   # same as two-stage
COMMAND_THRESHOLD = 0.80       # same as your two-stage


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)

def pad_or_trim(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) < n:
        return np.pad(x, (0, n - len(x)))
    return x[:n]

def list_input_devices():
    print("\n🎛️ Input devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(f"  [{i}] {dev['name']} (default_sr={dev['default_samplerate']})")
    print()

def record_1s(device=None):
    dev = sd.query_devices(device, "input") if device is not None else sd.query_devices(None, "input")
    sr = int(dev["default_samplerate"])
    print(f"🎛️ Using mic: {dev['name']}")
    print(f"🎛️ Device SR: {sr}")

    n = int(sr * DURATION)
    audio = sd.rec(n, samplerate=sr, channels=1, dtype="float32", blocking=True, device=device)
    audio = np.squeeze(audio)
    return audio, sr

def resample_to_target(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR:
        return x.astype(np.float32)
    if resample_poly is None:
        raise RuntimeError("Need scipy for resampling: pip install scipy")
    print(f"🔁 Resampling {sr} Hz → {TARGET_SR} Hz")
    return resample_poly(x, TARGET_SR, sr).astype(np.float32)

def make_spec_mode_c(wave_48k: np.ndarray, target_len: int) -> tf.Tensor:
    """
    MATCHES your two-stage code:
    - pad/trim waveform
    - STFT
    - abs magnitude only
    - add channel dim
    """
    wave_48k = pad_or_trim(wave_48k, target_len)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)

    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)
    spec = spec[..., tf.newaxis]
    return spec

def predict_command(command_model, wave_48k_1s: np.ndarray):
    wave_48k_1s = pad_or_trim(wave_48k_1s, CMD_LEN)
    spec = make_spec_mode_c(wave_48k_1s, CMD_LEN)
    X = spec[tf.newaxis, ...]
    logits = command_model.predict(X, verbose=0)[0]
    probs = softmax_np(logits)
    best = int(np.argmax(probs))
    return best, float(probs[best]), probs, logits

def main():
    print("📦 Building command model...")
    command_model = build_command_model()

    print("📥 Loading weights...")
    command_model.load_weights(CMD_WEIGHTS)
    print("✅ Model ready.\n")

    list_input_devices()
    device = None
    choice = input("Use a specific mic device index? (press ENTER for default): ").strip()
    if choice != "":
        try:
            device = int(choice)
        except ValueError:
            print("Invalid input, using default device.")
            device = None

    print("\nPress ENTER to record 1 second. Ctrl+C to quit.")

    while True:
        input("\n▶ ENTER to record...")

        audio, sr = record_1s(device=device)

        rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
        peak = float(np.max(np.abs(audio)) + 1e-12)
        print(f"🎧 RMS={rms:.4f} | peak={peak:.4f}")

        # Same silence gate as two-stage
        if rms < RMS_SILENCE_THRESHOLD:
            print("🟡 Silence gate hit. Ignoring.")
            continue

        wave_48k = resample_to_target(audio, sr)

        # Command prediction
        best_i, best_p, probs, logits = predict_command(command_model, wave_48k)
        pred_label = LABELS[best_i]

        print("\nRAW logits:", [float(x) for x in logits])
        print("SOFTMAX probs:", [float(x) for x in probs])

        print(f"\n🤖 Command candidate: {pred_label} | prob={best_p:.3f}")

        print("\nAll class probabilities:")
        for i, name in enumerate(LABELS):
            print(f"  {name:20s}: {float(probs[i]):.4f}")

        if best_p < COMMAND_THRESHOLD:
            print(f"\n⛔ Command confidence below threshold ({COMMAND_THRESHOLD}). Ignoring.")
            continue

        simple_cmd = MODEL_TO_SIMPLE.get(pred_label)
        if simple_cmd:
            print(f"\n➡️ Simple command: {simple_cmd}")
        else:
            print("\n🟡 Not a movement command.")

if __name__ == "__main__":
    main()
