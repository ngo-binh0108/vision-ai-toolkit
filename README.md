# Vision AI Toolkit

Computer vision built from **pretrained models only, with no training or fine-tuning**.
Upload a photo and the toolkit can describe it, classify it against labels you type, find any object
you can name, answer questions about it, or search a whole folder of images by meaning.

## Features

| Task | Model (Hugging Face) | What it does |
|---|---|---|
| Captioning | `Salesforce/blip-image-captioning-base` | Writes a sentence describing the image |
| Zero-shot classification | `openai/clip-vit-base-patch32` | Scores the image against any labels you type, no fixed class list |
| Open-vocabulary detection | `google/owlv2-base-patch16-ensemble` | Draws boxes around objects named in plain text ("red car", "coffee mug") |
| Visual question answering | `dandelin/vilt-b32-finetuned-vqa` | Answers short questions: "How many dogs?", "What color is the bus?" |
| Semantic image search | `openai/clip-vit-base-patch32` | Finds images in a folder by a text query or by a similar image |

Each model downloads automatically on first use and is loaded only when its task is first called.
Everything runs on a CPU, and a CUDA or Apple Silicon GPU is picked up automatically when present.

## How it works

```
                ┌── BLIP ───────────► caption
                ├── CLIP ── image·text similarity ──► label probabilities
 image ──► PIL ─┼── OWLv2 ── boxes + scores ── NMS ──► annotated image, counts
                └── ViLT ── + question ──► answers

 folder ──► CLIP image embeddings ──► in-memory index ◄── CLIP text / image query ──► top-k matches
```

Zero-shot classification and search use the same CLIP model: images and text are embedded into one
shared vector space, and the cosine similarity between them is the score.

## Quick start

```bash
git clone https://github.com/ngo-binh0108/vision-ai-toolkit.git
cd vision-ai-toolkit
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_samples.py      # optional: a few COCO photos into samples/
```

**Web UI**

```bash
python app.py          # open http://127.0.0.1:7860
```

Tabs: **Caption**, **Classify**, **Detect**, **Ask**, **Search**.

**Command line**

```bash
python cli.py caption  samples/cats.jpg
python cli.py classify samples/cats.jpg --labels "cat, dog, bird"
python cli.py detect   samples/cats.jpg --labels "cat, remote control" --out detected.jpg
python cli.py ask      samples/cats.jpg "How many cats are there?"
python cli.py search   "a person on a skateboard" --folder samples -k 3
```

**Python**

```python
from vision_toolkit import VisionToolkit, draw_detections, zero_shot_classify

tk = VisionToolkit()
print(tk.captioner.caption("samples/cats.jpg"))
print(zero_shot_classify(tk.clip, "samples/cats.jpg", ["cat", "dog"]))
dets = tk.detector.detect("samples/cats.jpg", ["cat", "remote control"])
tk.index.build("samples"); print(tk.index.search_text("skateboard", k=2))
```

## Configuration

Set environment variables to override the defaults:

| Variable | Default | Description |
|---|---|---|
| `CAPTION_MODEL` | `Salesforce/blip-image-captioning-base` | e.g. `Salesforce/blip-image-captioning-large` |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | e.g. `openai/clip-vit-large-patch14` |
| `DETECT_MODEL` | `google/owlv2-base-patch16-ensemble` | e.g. `google/owlvit-base-patch32` (faster) |
| `VQA_MODEL` | `dandelin/vilt-b32-finetuned-vqa` | Any ViLT VQA checkpoint |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `DETECT_THRESHOLD` | `0.2` | Minimum detection score |
| `IMAGES_DIR` | `samples` | Default folder for search |

## Project structure

```
vision_toolkit/
  config.py      settings, environment overrides, device selection
  captioner.py   BLIP image captioning
  clip.py        CLIP encoder and zero-shot classification
  detector.py    OWLv2 open-vocabulary detection, IoU and non-max suppression
  vqa.py         ViLT visual question answering
  search.py      folder image index with text and image queries
  drawing.py     draw labeled boxes
  toolkit.py     lazy loader for all models
app.py           Gradio web UI
cli.py           command line
scripts/         sample image downloader
tests/           unit tests (no model download needed)
```

## Tests

```bash
pytest -q
```

The tests replace the neural networks with small fakes, so they run in about a second without
downloading anything.

## License

MIT. Sample images are downloaded from the [COCO dataset](https://cocodataset.org) and are not stored
in this repository.
