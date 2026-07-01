# Example audio samples

A tiny, illustrative subset of the four data categories this pipeline uses — just
enough to show the shape of the data. The **full dataset (~2.8 GB) is not committed**;
it is regenerable and lives under `.gitignore`. Rebuild it with:

```bash
python download_negatives.py     # general negatives (LibriSpeech) + noise (ESC-50)
python generate_dataset.py       # positives + hard negatives + sliced negatives + manifest
```

## What's here

| Folder            | Label           | What it is                                             | Source in this subset            |
|-------------------|-----------------|--------------------------------------------------------|----------------------------------|
| `positive/`       | `positive`      | The wake word itself ("hey zen"), synthesized with TTS | Piper TTS                        |
| `hard_negative/`  | `hard_negative` | Confusable near-misses ("hey ben", "hey jen", …)       | Piper TTS                        |
| `negative/`       | `negative`      | General speech that must NOT trigger, auto-sliced      | LibriSpeech dev-clean            |
| `noise/`          | (augmentation)  | Environmental noise mixed in during augmentation       | ESC-50                           |

Positive/hard-negative/negative clips are 16 kHz mono WAV. The noise clips are the
original ESC-50 files; the pipeline resamples everything to 16 kHz mono internally
(see `audio:` in `config/hey_zen.yaml`). Noise is not classified, so it does not
appear in `manifest.csv`.

## Credits / licensing of the sample data

- **LibriSpeech** (negatives) — Vassil Panayotov et al., CC BY 4.0.
- **ESC-50** (noise) — Karol J. Piczak, CC BY-NC 3.0.

These few clips are included only as format examples. If you redistribute a full
dataset, follow each source's license.
