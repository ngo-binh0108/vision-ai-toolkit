"""Unit tests that need no model download: real models are replaced by small fakes."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vision_toolkit import ImageIndex, draw_detections, zero_shot_classify
from vision_toolkit.detector import Detection, Detector, count_by_label, iou, non_max_suppression
from vision_toolkit.utils import l2_normalize, list_images, load_image, parse_labels, softmax
from vision_toolkit.vqa import VisualQA

COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}


class FakeEncoder:
    """Embeds an image as its mean RGB color and a text by the color word it contains."""

    logit_scale = 100.0

    def embed_images(self, images, batch_size=16):
        vecs = [np.asarray(load_image(img), dtype=np.float32).mean(axis=(0, 1)) + 1e-3 for img in images]
        return l2_normalize(np.stack(vecs))

    def embed_texts(self, texts):
        vecs = []
        for text in texts:
            rgb = next((c for name, c in COLORS.items() if name in text), (1, 1, 1))
            vecs.append(np.array(rgb, dtype=np.float32) + 1e-3)
        return l2_normalize(np.stack(vecs))


def solid(color, size=(32, 32)):
    return Image.new("RGB", size, COLORS[color])


def test_parse_labels_splits_strips_and_dedupes():
    assert parse_labels(" cat, dog; Cat\nred car ,, ") == ["cat", "dog", "red car"]
    assert parse_labels(["a", " b ", "A"]) == ["a", "b"]


def test_softmax_sums_to_one():
    p = softmax(np.array([1.0, 2.0, 3.0]))
    assert p.sum() == pytest.approx(1.0)
    assert p.argmax() == 2


def test_load_image_converts_to_rgb():
    gray = Image.new("L", (4, 4), 128)
    assert load_image(gray).mode == "RGB"
    assert load_image(np.zeros((4, 4, 3), dtype=np.uint8)).size == (4, 4)


def test_zero_shot_classify_ranks_correct_label_first():
    result = zero_shot_classify(FakeEncoder(), solid("green"), ["red", "green", "blue"])
    assert result[0][0] == "green"
    assert sum(p for _, p in result) == pytest.approx(1.0)
    assert zero_shot_classify(FakeEncoder(), solid("green"), []) == []


def test_image_index_text_and_image_search(tmp_path):
    for color in COLORS:
        solid(color).save(tmp_path / f"{color}.png")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "notes.txt").write_text("ignored")

    index = ImageIndex(FakeEncoder())
    assert index.build(tmp_path) == 3  # broken file skipped, txt ignored

    top_path, top_score = index.search_text("something blue", k=1)[0]
    assert top_path.name == "blue.png" and top_score > 0.99
    assert index.search_image(solid("red"), k=2)[0][0].name == "red.png"
    assert len(index.search_text("red", k=10)) == 3

    cache = tmp_path / "index.npz"
    index.save(cache)
    reloaded = ImageIndex(FakeEncoder())
    assert reloaded.load(cache) == 3
    assert reloaded.search_text("green", k=1)[0][0].name == "green.png"


def test_empty_index_returns_nothing(tmp_path):
    index = ImageIndex(FakeEncoder())
    assert index.build(tmp_path / "missing") == 0
    assert index.search_text("red") == []
    assert list_images(tmp_path / "missing") == []


def test_iou_and_nms():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    dets = [
        Detection("cat", 0.9, (0, 0, 10, 10)),
        Detection("cat", 0.6, (1, 1, 10, 10)),  # duplicate of the first
        Detection("dog", 0.5, (1, 1, 10, 10)),  # same place, different label: kept
        Detection("cat", 0.4, (50, 50, 60, 60)),  # separate cat: kept
    ]
    kept = non_max_suppression(dets, 0.5)
    assert [(d.label, d.score) for d in kept] == [("cat", 0.9), ("dog", 0.5), ("cat", 0.4)]
    assert count_by_label(kept) == {"cat": 2, "dog": 1}
    assert count_by_label([]) == {}


def test_detector_with_fake_pipeline():
    def fake_pipe(image, candidate_labels, threshold):
        assert candidate_labels == ["cat"]
        return [
            {"score": 0.8, "label": "cat", "box": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}},
            {"score": 0.7, "label": "cat", "box": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 9}},
            {"score": 0.1, "label": "cat", "box": {"xmin": 20, "ymin": 20, "xmax": 30, "ymax": 30}},
        ]

    dets = Detector(pipe=fake_pipe).detect(solid("red"), ["cat"], threshold=0.2)
    assert len(dets) == 1 and dets[0].box == (0, 0, 10, 10)
    assert Detector(pipe=fake_pipe).detect(solid("red"), []) == []


def test_draw_detections_keeps_size_and_marks_pixels():
    img = Image.new("RGB", (100, 80), (255, 255, 255))
    out = draw_detections(img, [Detection("cat", 0.9, (10, 30, 60, 70))])
    assert out.size == img.size
    assert out.getpixel((10, 50)) != (255, 255, 255)
    assert img.getpixel((10, 50)) == (255, 255, 255)  # original untouched


def test_vqa_with_fake_pipeline():
    def fake_pipe(image, question, top_k):
        return [{"answer": "2", "score": 0.9}, {"answer": "3", "score": 0.05}][:top_k]

    qa = VisualQA(pipe=fake_pipe)
    assert qa.ask(solid("blue"), "How many cats?", top_k=1) == [("2", 0.9)]
    assert qa.ask(solid("blue"), "   ") == []
