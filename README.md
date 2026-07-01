# Custom Wake-Word Data Generation & Training Pipeline

A **completely local, offline** pipeline for building a small **custom wake-word
detector** — you pick the phrase, it generates the data, trains a tiny neural net,
and exports a **TensorFlow Lite** model (float32 + INT8) suitable for
**microWakeWord-style inference** on an ESP32-S3 (`esp-tflite-micro` + `esp-nn`).

Everything runs on your own machine (Windows or Linux) with Python — no cloud, no
accounts, no data leaving your computer. The whole thing is config-driven: change one
line to train a different wake word.

> This repo ships with **"Hey Zen"** as the worked example (config, sample clips,
> generated model), but nothing about the code is specific to that phrase. See
> [**Train your own wake word**](#train-your-own-wake-word).

> **Status:** ✅ complete — dataset generation, preprocessing, augmentation, models,
> training, evaluation, TFLite/ESP32 export, and the live mic test are all implemented
> and covered by a `pytest` suite. On-device firmware integration is a separate project.

---

## How it works

```
  download_negatives.py        generate_dataset.py            train.py
 ┌─────────────────────┐     ┌──────────────────────┐     ┌──────────────────┐
 │ LibriSpeech (speech │     │ TTS positives ("hey  │     │ tf.data pipeline │
 │ negatives) + ESC-50 │ ──▶ │ zen"), TTS hard      │ ──▶ │ + on-the-fly     │ ──▶
 │ (noise)             │     │ negatives, sliced    │     │ augmentation,    │
 └─────────────────────┘     │ negatives, manifest  │     │ small CNN        │
                             └──────────────────────┘     └──────────────────┘
                                                                    │
        test_mic.py            export_tflite.py / export_esp.py     ▼
     ┌──────────────────┐     ┌──────────────────────┐     ┌──────────────────┐
     │ say it into your │ ◀── │ float32 + INT8 TFLite │ ◀── │ evaluate.py:     │
     │ laptop mic       │     │ (+ C arrays for ESP)  │     │ metrics, thresh. │
     └──────────────────┘     └──────────────────────┘     └──────────────────┘
```

The classifier scores a fixed audio window (16 kHz mono); on-device that window slides
in real time. Positives and confusable "hard negatives" are synthesized with TTS,
general negatives come from real speech, and noise is mixed in during augmentation so
the model stays robust in a real room.

---

## Quick start

```bash
# 1. environment (one-time)
conda env create -f environment.yml
conda activate heyzen

# 2. Piper voices (one-time) — see "Piper TTS" below

# 3. build data -> train -> evaluate -> export, all in one go
python download_negatives.py     # LibriSpeech negatives + ESC-50 noise
python run_all.py                # generate -> train -> evaluate -> export

# 4. try it live
python test_mic.py               # say your wake word into the laptop mic

# no Piper installed yet? prove the wiring end-to-end in seconds:
python run_all.py --smoke --tts silence
```

Prefer to run the stages yourself? See the step-by-step sections below.

---

## Installation

A dedicated **conda env on Python 3.11** is used (newer interpreters lack stable
TensorFlow wheels). From the project root:

```bash
conda env create -f environment.yml
conda activate heyzen
pytest                           # optional: verify the install + scaffold
```

`ffmpeg` and `libsndfile` come from conda-forge so `librosa`/`soundfile` can decode
mp3/m4a/flac (useful when you add your own audio as negatives). A plain
`pip install -r requirements.txt` also works if you manage Python yourself.

> **Path with a space?** If you cloned into a folder whose name contains a space,
> quote it in shell commands (`cd "path/to/wakeword training"`). Once you're inside,
> `python <script>.py` works normally.

### Piper TTS (primary voice engine)

Positive and hard-negative speech is synthesized with [Piper](https://github.com/rhasspy/piper).
On Windows the simplest path is the **standalone binary**:

1. Download a Piper release and unzip it to `piper/` (so `piper/piper.exe` exists).
2. Download a few voices (`*.onnx` + `*.onnx.json`) into `piper/voices/`.

Paths are configurable in `config/hey_zen.yaml` under `tts.piper`. If Piper is missing,
the pipeline automatically falls back to **pyttsx3** (offline SAPI5 voices on Windows),
so you can still produce a model without it.

---

## Train your own wake word

Everything is driven by `config/hey_zen.yaml`. To target a new phrase:

1. **Set the phrase.** Edit the top of the config:

   ```yaml
   wakeword: "hey zen"          # <- change to e.g. "computer", "hey maya", "ok house"
   ```

2. **List the confusables.** This is the biggest lever for precision — give the model
   near-misses that must *not* trigger, ideally sharing rhythm/rhyme with your phrase:

   ```yaml
   dataset:
     hard_negative_phrases:
       - "hey ben"
       - "hey jen"
       - "hey zane"
       - "zen"
       # ... swap these for words that rhyme with / sound like YOUR wake word
   ```

3. **(Strongly recommended) Record real samples of your voice.** A model trained on TTS
   alone rarely fires reliably on a real person in a real room:

   ```bash
   python record_samples.py --count 50                                   # your wake word
   python record_samples.py --count 30 --label hard_negative --phrase "hey ben"
   ```

   Recordings land in `dataset/<label>/recorded/` and are folded in automatically on the
   next `generate_dataset.py` run. `record_hey_zen.py` is a zero-dependency, standalone
   recorder you can send to friends to crowdsource more voices.

4. **Regenerate and retrain:**

   ```bash
   python run_all.py                # generate -> train -> evaluate -> export
   ```

General negatives (`dataset/negative/`) are phrase-independent, so you don't need to
change them. Want to keep multiple wake words side by side? Copy the config
(`config/my_word.yaml`) and pass `--config config/my_word.yaml` to any script.

---

## Step by step

### 1. Dataset

```bash
python download_negatives.py         # starter negatives (LibriSpeech) + noise (ESC-50)
python generate_dataset.py           # positives + hard negatives + sliced negatives + manifest
python generate_dataset.py --smoke   # tiny fast check
```

Positives and hard negatives are synthesized; general negatives in `dataset/negative/`
are real speech, auto-sliced to the window length. For best false-accept robustness,
drop your own domain audio (TV, music, your room) into `dataset/negative/` too — it gets
sliced in automatically. Everything is recorded in `dataset/manifest.csv`. A tiny sample
of each category is committed under [`examples/`](examples/README.md).

### 2. Training

```bash
python train.py                      # reads the manifest directly; --resume to continue
python train.py --arch tiny_cnn      # ds_cnn (default) | tiny_cnn | mobilenet_tiny
```

Live loss/metric plots are redrawn each epoch to `output/plots/`, TensorBoard logs to
`output/logs/tensorboard/`, checkpoints to `output/checkpoints/`, and the full metric
suite to `output/training_metrics.json`. (`python preprocess.py` optionally caches
features for faster experiments — not required.)

### 3. Evaluation

```bash
python evaluate.py                   # test split
```

Writes `output/evaluation_report.md` with per-category and per-confusable-phrase metrics,
a confusion matrix, and a recommended detection threshold (based on false-positives/hour).

### 4. Export + live mic test

```bash
python export_tflite.py              # -> output/hey_zen[_quantized].tflite + labels.txt
python export_tflite.py --c-array    # also an embeddable C header

python test_mic.py                   # say your wake word into the laptop mic
python test_mic.py --model output/hey_zen_quantized.tflite   # test the INT8 model
python test_mic.py --wav recording.wav                       # score a file
python test_mic.py --self-test                               # no mic; synthetic checks
python test_mic.py --list-devices
```

Run the **entire pipeline** end to end at any time with `python run_all.py`
(add `--smoke --tts silence` for a fast wiring check that needs no Piper).

---

## Configuration

All behaviour lives in `config/hey_zen.yaml` — nothing is hard-coded in the Python.
The audio contract, feature frontend (log-mel / MFCC / TFLM micro-frontend), dataset
targets and splits, TTS engines and voice ranges, augmentation, model architecture,
training schedule, export, evaluation, and mic-test settings are all there. Override the
file per-run with `--config path/to/other.yaml`.

## Project layout

```
config/         hey_zen.yaml             single source of truth
common/         config / logging / paths helpers
datagen/        TTS + phrase variation for positives & hard negatives
preprocessing/  audio I/O + feature frontends (log-mel / MFCC)
augmentation/   noise · time-shift · gain · reverb
models/         ds_cnn · tiny_cnn · mobilenet_tiny
training/       tf.data pipeline + training loop + callbacks
evaluation/     metrics · confusion matrix · thresholds
inference/      shared predictor used by evaluate + test_mic
export/         float32 + INT8 TFLite conversion
dataset/        positive · hard_negative · negative · noise (+ manifest.csv)  [gitignored]
examples/       a tiny committed subset of each data category
output/          models + reports + plots + logs + checkpoints              [gitignored]
tests/          pytest unit tests
```

## Scripts

| Script                 | What it does                                                      |
|------------------------|------------------------------------------------------------------|
| `download_negatives.py`| Fetch LibriSpeech (negatives) + ESC-50 (noise) starter sets      |
| `generate_dataset.py`  | Synthesize positives + hard negatives, slice negatives, manifest |
| `record_samples.py`    | Record real speech from your mic into the dataset                |
| `record_hey_zen.py`    | Standalone, zero-dependency recorder to crowdsource voices       |
| `preprocess.py`        | (Optional) precompute/cache features for faster runs             |
| `train.py`             | Train the classifier (`--arch`, `--resume`)                      |
| `evaluate.py`          | Metrics, confusion matrix, threshold report                      |
| `export_tflite.py`     | Export float32 + INT8 TFLite (+ optional C array)                |
| `export_esp.py`        | Emit ESP32-S3 firmware headers (model + matching C log-mel frontend) |
| `receive_samples.py`   | Capture on-device clips from an ESP32-S3 over serial             |
| `test_mic.py`          | Live laptop-mic test / score a WAV / self-test                   |
| `run_all.py`           | Run the whole pipeline end to end                                |

## Outputs

```
output/hey_zen.tflite             float32 model
output/hey_zen_quantized.tflite   INT8 model (target < 250 KB)
output/labels.txt
output/training_metrics.json
output/evaluation_report.md
output/esp/                        C headers when you run export_esp.py
```

## ESP32-S3 deployment *(separate phase)*

Once the INT8 model is trained and validated on the laptop mic, `export_esp.py` emits a
byte-array model plus a C log-mel frontend computed with the *same* functions used in
training, so on-device features match `librosa`. Wiring those into firmware
(`esp-tflite-micro`, tensor-arena sizing, sliding-window cadence) and collecting
device-mic clips with `receive_samples.py` for a refinement retrain is handled in the
firmware project.

## License / data credits

The committed sample clips derive from **LibriSpeech** (CC BY 4.0) and **ESC-50**
(CC BY-NC 3.0); see [`examples/README.md`](examples/README.md). Respect each source's
license if you redistribute a full dataset.
