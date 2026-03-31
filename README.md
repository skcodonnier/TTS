# Pocket TTS — Zero-Shot Voice Cloning

Local, offline text-to-speech voice cloning using [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (100M params). Clone any voice from a short 10-15 second audio sample. Runs entirely on CPU — no GPU, no API keys, no internet after setup.

## How It Works

```
dataset/shantanu.wav (15s voice clip)
        |
        v
  [Normalize] --> [Denoise] --> [Mimi Encoder] --> Voice Embedding
                                                        |
                                                        v
"Hello world" --> [Tokenizer] --> [CALM Transformer] --> [Mimi Decoder] --> [Resample] --> output.wav
                                    (100M params)         (24kHz)          (48kHz)
```

1. **You provide** a ~15 second WAV recording of any voice
2. **Pocket TTS extracts** a voice embedding (saved as `.safetensors` for instant reuse)
3. **You provide text** and the model generates speech that sounds like that voice
4. **Output** is a high-quality 48kHz WAV file

No training. No fine-tuning. Just record once, clone forever.

## Quick Start

### 1. Setup

```bash
# Clone the repo
git clone https://github.com/skcodonnier/TTS.git
cd TTS

# Create virtual environment
python -m venv venv

# Activate (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Bash/Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**System requirement:** [ffmpeg](https://ffmpeg.org/download.html) must be installed and on PATH.

```bash
# Windows
winget install ffmpeg

# Mac
brew install ffmpeg

# Linux
sudo apt install ffmpeg
```

### 2. First-Time HuggingFace Auth (one-time only)

The voice cloning model requires accepting [Kyutai's license terms](https://huggingface.co/kyutai/pocket-tts):

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Accept the terms at [huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)
3. Login locally:

```bash
python -c "from huggingface_hub import login; login()"
```

This is a **one-time** step. After the model downloads (~120MB), everything runs offline.

### 3. Add Your Voice

Drop a WAV file (10-15 seconds of natural speech) into the `dataset/` folder:

```
dataset/
  yourname.wav
```

### 4. Generate Speech

```bash
python instant_clone.py --voice yourname --text "Hello, this is my cloned voice."
```

Output is saved to `output/yourname_output.wav`.

## Usage

### Basic

```bash
python instant_clone.py --voice shantanu --text "Any text you want to say."
```

### Custom Output Path

```bash
python instant_clone.py --voice shantanu --text "Hello world." --out my_output.wav
```

### Streaming (real-time playback while generating)

```bash
python instant_clone.py --voice shantanu --text "Streaming test." --stream
```

### List Available Voices

```bash
python instant_clone.py --list
```

### All Options

| Flag | Default | Description |
|------|---------|-------------|
| `--voice` | required | Voice name from `dataset/` folder (without `.wav`) |
| `--text` | required | Text to synthesize |
| `--out` | auto | Output file path (default: `output/<voice>_output.wav`) |
| `--stream` | off | Play audio in real-time as it generates |
| `--sample-rate` | 48000 | Output sample rate: `44100` or `48000` |
| `--temp` | 0.7 | Generation temperature (higher = more variation) |

## Project Structure

```
TTS/
  instant_clone.py    # Main script
  requirements.txt    # Python dependencies
  dataset/            # Drop reference .wav files here (one per person)
    shantanu.wav
    alice.wav
  output/             # Generated audio goes here
    shantanu_output.wav
```

## Recording Tips

For the best cloning quality:

- **Quiet room** with minimal echo (closets work great)
- **6-8 inches** from the microphone
- **Speak naturally** for 10-15 seconds — don't read robotically
- **Consistent volume** — no whispers or shouts
- **16-bit WAV** at 16kHz or higher sample rate
- **No background noise** — turn off fans, music, TV

## How It Works (Technical)

| Component | Role |
|-----------|------|
| **Pocket TTS** (100M params) | CALM Transformer — generates speech conditioned on voice + text |
| **Mimi Encoder** | Compresses reference audio into a voice embedding |
| **Mimi Decoder** | Converts model output (continuous latents) into audio waveform |
| **pydub** | Peak-normalizes reference audio to -3 dBFS |
| **scipy** | Resamples from native 24kHz to 48kHz output |
| **soundfile** | Writes the final WAV file |

The model uses **CALM** (Continuous Audio Language Models) — it generates continuous audio latents instead of discrete tokens, producing more natural-sounding speech.

Voice embeddings are cached as `.safetensors` files next to the reference audio for instant reuse on subsequent runs.

## Requirements

- Python 3.10+
- ffmpeg
- ~120 MB disk for model weights (auto-downloaded on first run)
- ~1 GB RAM during inference
- No GPU needed

## Troubleshooting

**"ffmpeg not found"** — Install ffmpeg and restart your terminal.

**Slow generation** — Normal on CPU. Each sentence takes ~1 second. Use `--stream` for preview.

**Buffer underruns (streaming)** — Close CPU-heavy apps. Or skip `--stream` and play the output file after.

**"Maximum generation length reached without EOS"** — Reference audio is too long. Trim to 10-15 seconds.

**No internet after setup** — Correct. Once the model is downloaded and you've logged into HuggingFace once, everything runs fully offline. No tokens, no API, no costs.

## License

- **Pocket TTS** — [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (Kyutai Labs) — commercial use allowed with attribution
- All other dependencies — MIT / Apache 2.0
