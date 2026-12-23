"""Gradio web UI for the Vision AI Toolkit. Run: python app.py, then open http://127.0.0.1:7860"""

from __future__ import annotations

import gradio as gr

from vision_toolkit import VisionToolkit, draw_detections, zero_shot_classify
from vision_toolkit.detector import count_by_label
from vision_toolkit.utils import parse_labels

tk = VisionToolkit()


def caption(image, prompt):
    if image is None:
        return "Upload an image first."
    return tk.captioner.caption(image, prompt=prompt or None)


def classify(image, labels_text):
    labels = parse_labels(labels_text)
    if image is None or not labels:
        return {}
    return dict(zero_shot_classify(tk.clip, image, labels))


def detect(image, labels_text, threshold):
    labels = parse_labels(labels_text)
    if image is None or not labels:
        return None, "Upload an image and enter at least one label."
    detections = tk.detector.detect(image, labels, threshold=threshold)
    counts = count_by_label(detections)
    summary = ", ".join(f"{label}: {n}" for label, n in counts.items()) or "Nothing found above the threshold."
    return draw_detections(image, detections), summary


def ask(image, question):
    if image is None or not question.strip():
        return {}
    return dict(tk.vqa.ask(image, question))


def build_index(folder):
    n = tk.index.build(folder)
    return f"Indexed {n} image(s) from '{folder}'."


def _gallery(results):
    return [(str(path), f"{score:.3f}") for path, score in results]


def search_text(query, k):
    if not len(tk.index):
        return []
    return _gallery(tk.index.search_text(query, int(k)))


def search_image(image, k):
    if image is None or not len(tk.index):
        return []
    return _gallery(tk.index.search_image(image, int(k)))


with gr.Blocks(title="Vision AI Toolkit") as demo:
    gr.Markdown(
        "# Vision AI Toolkit\nComputer vision with **pretrained models only**: no training, no fine-tuning."
    )

    with gr.Tab("Caption"):
        with gr.Row():
            cap_img = gr.Image(type="pil", label="Image")
            with gr.Column():
                cap_prompt = gr.Textbox(label="Optional prompt", placeholder="a photography of")
                cap_btn = gr.Button("Describe", variant="primary")
                cap_out = gr.Textbox(label="Caption")
        cap_btn.click(caption, [cap_img, cap_prompt], cap_out)

    with gr.Tab("Classify"):
        with gr.Row():
            cls_img = gr.Image(type="pil", label="Image")
            with gr.Column():
                cls_labels = gr.Textbox(label="Labels (comma separated)", value="cat, dog, car, person, food")
                cls_btn = gr.Button("Classify", variant="primary")
                cls_out = gr.Label(label="Probabilities", num_top_classes=5)
        cls_btn.click(classify, [cls_img, cls_labels], cls_out)

    with gr.Tab("Detect"):
        with gr.Row():
            det_img = gr.Image(type="pil", label="Image")
            det_out = gr.Image(type="pil", label="Detections")
        det_labels = gr.Textbox(label="What to find (comma separated)", value="cat, remote control")
        det_thr = gr.Slider(0.05, 0.9, value=tk.settings.detect_threshold, step=0.05, label="Score threshold")
        det_btn = gr.Button("Detect", variant="primary")
        det_sum = gr.Textbox(label="Counts")
        det_btn.click(detect, [det_img, det_labels, det_thr], [det_out, det_sum])

    with gr.Tab("Ask"):
        with gr.Row():
            vqa_img = gr.Image(type="pil", label="Image")
            with gr.Column():
                vqa_q = gr.Textbox(label="Question", placeholder="How many cats are there?")
                vqa_btn = gr.Button("Ask", variant="primary")
                vqa_out = gr.Label(label="Answers")
        vqa_btn.click(ask, [vqa_img, vqa_q], vqa_out)

    with gr.Tab("Search"):
        with gr.Row():
            folder = gr.Textbox(label="Image folder", value=tk.settings.images_dir)
            idx_btn = gr.Button("Build index")
        idx_status = gr.Textbox(label="Status")
        k = gr.Slider(1, 20, value=6, step=1, label="Results")
        with gr.Row():
            query = gr.Textbox(label="Search by text", placeholder="a cat sleeping on a couch")
            q_img = gr.Image(type="pil", label="...or by a similar image")
        with gr.Row():
            txt_btn = gr.Button("Search text", variant="primary")
            img_btn = gr.Button("Search image")
        gallery = gr.Gallery(label="Results", columns=3)
        idx_btn.click(build_index, folder, idx_status)
        txt_btn.click(search_text, [query, k], gallery)
        query.submit(search_text, [query, k], gallery)
        img_btn.click(search_image, [q_img, k], gallery)


if __name__ == "__main__":
    demo.launch()
