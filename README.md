# From Text to Texture: Soundscapes for Literary Fiction

CS 1671 group project by Natalie Goldsworthy, Aidan Robin, Ava Luu and Nitin Chandran.

Given a novel, a **classifier** decides which sentences describe a sound and a **matcher** picks an
AudioCaps clip for each. The output is a JSON file the e-reader plays alongside the text.

* Classifiers: logistic regression (TF-IDF or MiniLM features), Qwen zero-shot and few-shot.
* Matchers: cosine similarity with TF-IDF, TF-IDF + POS, LSA or MiniLM; Qwen choosing from MiniLM's top 10.

## Setup

```
pip install -r requirements.txt
python -m nltk.downloader averaged_perceptron_tagger_eng
```

* MiniLM model: unpack [onnx.tar.gz](https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz) into `models/all-MiniLM-L6-v2/`.
* Qwen: put `SCI_LLM_API_KEY` (Pitt SCI LLM API) in `.env`.
* Clip download: needs `ffmpeg`.
* The EPUB and Kindle notes go in `data/raw/` (not committed).

## Run

```
# 1. book -> segments, and hand labels for chapters 1-6
python pipeline/preprocessing/process_book.py data/raw/hobbit.epub --id hobbit --title "The Hobbit"
python pipeline/preprocessing/align_notes.py data/raw/natalie_notes.html

# 2. AudioCaps captions, with speech/music clips flagged
python pipeline/preprocessing/build_audiocaps_csvs.py

# 3. classifiers (LR also reports leave-one-chapter-out scores)
python pipeline/classifier/train_classifier.py --features minilm   # or tfidf
python pipeline/classifier/llm_classify.py --mode zeroshot --chapters 6
python pipeline/classifier/llm_classify.py --mode fewshot --chapters 1 --train 2-6   # once per chapter

# 4. matchers, behind the MiniLM classifier
python pipeline/matching/match.py --method minilm --gate data/processed/hobbit.minilm.gate.csv   # or tfidf, tfidf_pos, lsa
python pipeline/matching/llm_match.py --candidates data/processed/hobbit.minilm.top10.csv

# 5. clip audio for the e-reader
python pipeline/preprocessing/download_audiocaps.py --out frontend_evaluation/ytid --soundscapes output/*.soundscape.json

# 6. e-reader / grading app (set OUTPUT_JSON_NAME in frontend_evaluation/.env)
python frontend_evaluation/HLT_eval_app.py
```

Soundscapes are written to `output/`. Grade tallies and kappa scripts are in `pipeline/manual-eval/`.

## Layout

| path | contents |
|---|---|
| `pipeline/preprocessing/` | EPUB cleaning, segmentation, label alignment, AudioCaps data, clip download |
| `pipeline/classifier/` | logistic regression and Qwen classifiers |
| `pipeline/matching/` | TF-IDF, POS, LSA, MiniLM and Qwen matchers |
| `pipeline/manual-eval/` | grading tallies and agreement |
| `frontend_evaluation/` | e-reader and grading app, clip audio |
| `output/` | soundscape JSONs and graded files |
| `figures/` | report figures |

## Output format

```json
{"book": "The Hobbit",
 "segments": [
   {"id": 102, "char_start": 10847, "char_end": 10944,
    "text": "Just before tea-time there came a tremendous ring on the front-door bell, and then he remembered!",
    "has_sound": true,
    "clip": {"audiocaps_id": "10908", "start_sec": 70.0, "score": 0.59,
             "ytid": "3OVvstfC2xc", "caption": "A bell rings several times"}},
   {"id": 103, "...": "...", "has_sound": false, "clip": null}]}
```

Settings (C values, few-shot examples, token limits) are listed in the report's appendix.
