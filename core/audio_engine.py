import io
import math
import struct
import threading
import wave

try:
    import winsound
except ImportError:
    winsound = None


SEQUENCES = {
    "calibration": [
        (523.25, 0.09, 0.22),  # C5
        (783.99, 0.14, 0.24)   # G5
    ],
    "correct": [
        (523.25, 0.08, 0.24),  # C5
        (659.25, 0.08, 0.25),  # E5
        (783.99, 0.16, 0.28)   # G5
    ],
    "intermediate": [
        (440.00, 0.10, 0.22),  # A4
        (587.33, 0.14, 0.22)   # D5
    ],
    "wrong": [
        (392.00, 0.11, 0.20),  # G4
        (329.63, 0.16, 0.20)   # E4
    ],
    "complete": [
        (523.25, 0.08, 0.24),  # C5
        (659.25, 0.08, 0.25),  # E5
        (783.99, 0.08, 0.26),  # G5
        (1046.50, 0.22, 0.28)  # C6
    ]
}


def play_cue(cue_type, enabled=True):
    if not enabled or winsound is None:
        return

    notes = SEQUENCES.get(cue_type)
    if not notes:
        return

    def _render_and_play():
        try:
            sample_rate = 22050
            pcm_frames = bytearray()

            for freq, dur, amp in notes:
                total_samples = int(sample_rate * dur)
                fade_samples = max(1, int(sample_rate * 0.018))

                for i in range(total_samples):
                    t = i / sample_rate
                    wave_val = (
                        0.85 * math.sin(2.0 * math.pi * freq * t)
                        + 0.15 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
                    )
                    if i < fade_samples:
                        env = i / fade_samples
                    elif i > total_samples - fade_samples:
                        env = (total_samples - i) / fade_samples
                    else:
                        env = 1.0

                    sample = int(32767 * amp * env * wave_val)
                    pcm_frames.extend(struct.pack("<h", sample))

            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(bytes(pcm_frames))

            winsound.PlaySound(
                wav_buffer.getvalue(),
                winsound.SND_MEMORY
            )
        except Exception:
            pass

    threading.Thread(target=_render_and_play, daemon=True).start()