"""Instant voice cloning with Pocket TTS (100M params, CPU-only).

Zero-shot voice cloning from a short (~10s) reference audio sample.
Runs entirely offline on CPU — no GPU required.

RECORDING TIPS FOR BEST RESULTS:
  - Use a quiet room with minimal echo (closets work great)
  - Hold the microphone 6-8 inches (15-20 cm) from your mouth
  - Speak naturally for 10 seconds — don't read robotically
  - Aim for consistent volume; avoid whispers or shouts
  - Save as 16-bit WAV at 16 kHz or higher sample rate
  - Avoid background music, fans, or ambient noise

TROUBLESHOOTING BUFFER UNDERRUNS (streaming mode):
  - Close other CPU-heavy applications during generation
  - Use --stream only for preview; the output file is always saved regardless
  - If pauses are unacceptable, omit --stream and play the file after generation
  - Try --sample-rate 44100 to slightly reduce resampling cost

Folder structure:
  dataset/          <- drop reference WAV files here, named by person
    my.wav
    alice.wav
    bob.wav
  output/           <- generated audio goes here

Usage:
  python instant_clone.py --voice my --text "Hello world."
  python instant_clone.py --voice alice --text "Hello world." --stream
  python instant_clone.py --voice bob --text "Hi." --out custom_name.wav
  python instant_clone.py --list
"""

import os

# Disable CUDA before any torch import to guarantee CPU-only execution.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import argparse
import math
import pathlib
import queue
import tempfile
import threading

# Paths relative to the script's location
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "dataset"
OUTPUT_DIR = SCRIPT_DIR / "output"

import numpy as np
import torch

torch.set_default_device("cpu")

import soundfile as sf
from scipy.signal import resample as scipy_resample
from scipy.signal import resample_poly
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

from pocket_tts import TTSModel, export_model_state


# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------

def denoise_audio(samples: np.ndarray, sr: int) -> np.ndarray:
    """Remove background noise while preserving voice.

    Falls back to returning the original samples if noisereduce
    is not installed or fails.
    """
    try:
        import noisereduce as nr
        print("Applying noise reduction...")
        cleaned = nr.reduce_noise(y=samples, sr=sr, prop_decrease=0.8)
        return cleaned
    except ImportError:
        print("(noisereduce not installed — skipping noise reduction)")
        return samples
    except Exception as e:
        print(f"(noise reduction failed: {e} — using original audio)")
        return samples


def normalize_audio(ref_path: str, target_dbfs: float = -3.0) -> str:
    """Denoise and peak-normalize a reference audio file to *target_dbfs*.

    Returns the path to a temporary WAV file containing the processed audio.
    The caller is responsible for deleting it when done.
    """
    try:
        segment = AudioSegment.from_file(ref_path)
    except FileNotFoundError:
        print(
            "Error: ffmpeg is required for audio processing but was not found.\n"
            "Install it with one of:\n"
            "  winget install ffmpeg\n"
            "  choco install ffmpeg\n"
            "  https://ffmpeg.org/download.html"
        )
        sys.exit(1)
    except CouldntDecodeError:
        print(f"Error: Could not decode audio file: {ref_path}")
        print("Ensure the file is a valid audio format (WAV, MP3, FLAC, etc.).")
        sys.exit(1)

    # Convert to numpy for noise reduction
    sr = segment.frame_rate
    samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
    if segment.channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1)
    samples = samples / (2 ** 15)  # normalize int16 to float

    # Denoise
    samples = denoise_audio(samples, sr)

    # Convert back to pydub for peak normalization
    samples_int16 = (samples * (2 ** 15)).clip(-32768, 32767).astype(np.int16)
    segment = AudioSegment(
        data=samples_int16.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )

    gain = target_dbfs - segment.max_dBFS
    segment = segment.apply_gain(gain)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    segment.export(tmp.name, format="wav")
    return tmp.name


def resample_audio(audio: torch.Tensor, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a 1-D torch audio tensor from *orig_sr* to *target_sr*.

    Uses polyphase resampling for integer ratios (faster), falling back to
    FFT-based resampling otherwise.  Returns a float32 numpy array.
    """
    samples = audio.cpu().numpy().squeeze()

    if orig_sr == target_sr:
        return samples.astype(np.float32)

    gcd = math.gcd(target_sr, orig_sr)
    up = target_sr // gcd
    down = orig_sr // gcd

    # resample_poly is much faster when the ratio is a small integer
    if up <= 16 and down <= 16:
        resampled = resample_poly(samples, up, down)
    else:
        num_samples = int(len(samples) * target_sr / orig_sr)
        resampled = scipy_resample(samples, num_samples)

    return resampled.astype(np.float32)


# ---------------------------------------------------------------------------
# Voice state caching
# ---------------------------------------------------------------------------

def load_or_create_voice_state(
    model: TTSModel,
    ref_path: str,
    cache: bool = False,
):
    """Extract a voice state from the reference audio.

    When *cache* is True the voice embedding is saved as a ``.safetensors``
    file next to the reference audio.  On subsequent calls the cached state
    is loaded directly, skipping normalization and feature extraction.
    """
    ref = pathlib.Path(ref_path)
    cache_path = ref.with_suffix(".safetensors")

    # Try loading from cache
    if cache and cache_path.exists():
        if cache_path.stat().st_mtime >= ref.stat().st_mtime:
            print(f"Loading cached voice state from {cache_path}")
            return model.get_state_for_audio_prompt(str(cache_path))

    # Normalize and extract
    normalized_path = None
    try:
        normalized_path = normalize_audio(ref_path)
        print("Extracting voice characteristics...")
        voice_state = model.get_state_for_audio_prompt(normalized_path)
    finally:
        if normalized_path and os.path.exists(normalized_path):
            os.unlink(normalized_path)

    # Optionally persist for next time
    if cache:
        export_model_state(voice_state, str(cache_path))
        print(f"Voice state cached to {cache_path}")

    return voice_state


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def clone_and_speak(
    text: str,
    reference_wav: str,
    output_path: str,
    stream: bool = False,
    sample_rate: int = 48000,
    temp: float = 0.7,
    cache_voice: bool = False,
) -> None:
    """Clone a voice from *reference_wav* and synthesize *text*.

    The generated audio is resampled to *sample_rate* and written to
    *output_path* as a WAV file.  When *stream* is True the audio is also
    played back in real-time via the default audio output device.
    """
    # --- validate inputs ---
    if not os.path.isfile(reference_wav):
        raise FileNotFoundError(
            f"Reference audio file not found: {reference_wav}"
        )

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # --- load model ---
    print("Loading Pocket TTS model (CPU)...")
    model = TTSModel.load_model(config="b6369a24", temp=temp)
    native_sr = model.sample_rate  # 24000 Hz

    # --- voice state ---
    voice_state = load_or_create_voice_state(
        model, reference_wav, cache=cache_voice
    )

    if stream:
        _generate_streaming(model, voice_state, text, output_path,
                            native_sr, sample_rate)
    else:
        _generate_batch(model, voice_state, text, output_path,
                        native_sr, sample_rate)


def _generate_batch(model, voice_state, text, output_path,
                    native_sr, sample_rate):
    """Generate audio in one shot, resample, and save."""
    print("Generating speech...")
    audio = model.generate_audio(voice_state, text)
    resampled = resample_audio(audio, native_sr, sample_rate)
    sf.write(output_path, resampled, sample_rate)
    print(f"Saved to {output_path}  ({sample_rate} Hz)")


def _generate_streaming(model, voice_state, text, output_path,
                        native_sr, sample_rate):
    """Generate audio in streaming mode with real-time playback."""
    try:
        import sounddevice as sd
    except ImportError:
        print(
            "Error: sounddevice is required for streaming playback.\n"
            "Install it with:  pip install sounddevice"
        )
        sys.exit(1)

    print(
        "Streaming speech (CPU playback may have intermittent pauses)..."
    )

    SENTINEL = None
    chunk_queue: queue.Queue = queue.Queue(maxsize=8)
    all_chunks: list[np.ndarray] = []

    def playback_worker():
        with sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32"
        ) as out_stream:
            while True:
                chunk = chunk_queue.get()
                if chunk is SENTINEL:
                    break
                out_stream.write(chunk.reshape(-1, 1))

    player = threading.Thread(target=playback_worker, daemon=True)
    player.start()

    for raw_chunk in model.generate_audio_stream(voice_state, text):
        resampled_chunk = resample_audio(raw_chunk, native_sr, sample_rate)
        all_chunks.append(resampled_chunk)
        chunk_queue.put(resampled_chunk)

    chunk_queue.put(SENTINEL)
    player.join()

    # Save the complete output to file
    full_audio = np.concatenate(all_chunks)
    sf.write(output_path, full_audio, sample_rate)
    print(f"Saved to {output_path}  ({sample_rate} Hz)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def list_voices():
    """Print all available voices from the dataset folder."""
    DATASET_DIR.mkdir(exist_ok=True)
    voices = sorted(p.stem for p in DATASET_DIR.glob("*.wav"))
    if not voices:
        print(f"No voices found. Drop .wav files into: {DATASET_DIR}")
        return
    print(f"Available voices ({len(voices)}):")
    for name in voices:
        cached = (DATASET_DIR / f"{name}.safetensors").exists()
        tag = "  [cached]" if cached else ""
        print(f"  - {name}{tag}")


def resolve_voice(name: str) -> pathlib.Path:
    """Resolve a voice name to its WAV file in the dataset folder."""
    wav = DATASET_DIR / f"{name}.wav"
    if not wav.exists():
        print(f"Error: Voice '{name}' not found.")
        print(f"Place a file named '{name}.wav' in: {DATASET_DIR}")
        print()
        list_voices()
        sys.exit(1)
    return wav


def main():
    parser = argparse.ArgumentParser(
        description="Clone a voice from a reference audio clip and generate speech.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  python instant_clone.py --voice my --text "Hello, world."
  python instant_clone.py --voice alice --text "Hello." --stream
  python instant_clone.py --voice bob --text "Hi." --out custom.wav
  python instant_clone.py --list

folder structure:
  dataset/     <- drop reference .wav files here (e.g. alice.wav, bob.wav)
  output/      <- generated audio is saved here

recording tips (for best cloning quality):
  - Record in a quiet room with minimal echo
  - Hold the mic 6-8 inches from your mouth
  - Speak naturally for ~10 seconds
  - Aim for consistent volume (no whispers or shouts)
  - Save as 16-bit WAV, 16 kHz+ sample rate

troubleshooting buffer underruns:
  - Close CPU-heavy applications during streaming
  - Use --stream for preview only; the file is always saved
  - Omit --stream and play the output file afterward for gap-free audio
  - Try --sample-rate 44100 to reduce resampling cost
""",
    )

    parser.add_argument(
        "--voice",
        help="Name of the voice from the dataset/ folder (without .wav extension)",
    )
    parser.add_argument(
        "--text",
        help="Text to synthesize in the cloned voice",
    )
    parser.add_argument(
        "--out",
        help="Output file path (default: output/<voice>_output.wav)",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_voices",
        help="List all available voices in the dataset/ folder",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="Play audio in real-time as it is generated",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=48000, choices=[44100, 48000],
        help="Output sample rate in Hz (default: 48000)",
    )
    parser.add_argument(
        "--temp", type=float, default=0.7,
        help="Generation temperature — higher = more variation (default: 0.7)",
    )

    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        return

    if not args.voice or not args.text:
        parser.error("--voice and --text are required (or use --list)")

    ref_wav = resolve_voice(args.voice)
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = args.out or str(OUTPUT_DIR / f"{args.voice}_output.wav")

    clone_and_speak(
        text=args.text,
        reference_wav=str(ref_wav),
        output_path=output_path,
        stream=args.stream,
        sample_rate=args.sample_rate,
        temp=args.temp,
        cache_voice=True,  # always cache for dataset voices
    )


if __name__ == "__main__":
    main()
