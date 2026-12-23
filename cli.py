"""Command-line interface for the Vision AI Toolkit.

Examples:
  python cli.py caption samples/cats.jpg
  python cli.py classify samples/cats.jpg --labels "cat, dog, bird"
  python cli.py detect samples/cats.jpg --labels "cat, remote control" --out detected.jpg
  python cli.py ask samples/cats.jpg "How many cats are there?"
  python cli.py search "a plate of food" --folder samples
"""

from __future__ import annotations

import argparse
import sys

from vision_toolkit import VisionToolkit, draw_detections, zero_shot_classify
from vision_toolkit.utils import load_image, parse_labels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Computer vision with pretrained models (no training).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("caption", help="describe an image")
    p.add_argument("image")
    p.add_argument("--prompt", default=None)

    p = sub.add_parser("classify", help="zero-shot classification with CLIP")
    p.add_argument("image")
    p.add_argument("--labels", required=True)

    p = sub.add_parser("detect", help="open-vocabulary object detection with OWLv2")
    p.add_argument("image")
    p.add_argument("--labels", required=True)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out", default=None, help="save the annotated image here")

    p = sub.add_parser("ask", help="visual question answering")
    p.add_argument("image")
    p.add_argument("question")

    p = sub.add_parser("search", help="search a folder of images by text")
    p.add_argument("query")
    p.add_argument("--folder", default=None)
    p.add_argument("-k", type=int, default=5)

    args = parser.parse_args(argv)
    tk = VisionToolkit()

    if args.command == "caption":
        print(tk.captioner.caption(args.image, prompt=args.prompt))

    elif args.command == "classify":
        for label, prob in zero_shot_classify(tk.clip, args.image, parse_labels(args.labels)):
            print(f"{prob:6.1%}  {label}")

    elif args.command == "detect":
        threshold = args.threshold if args.threshold is not None else tk.settings.detect_threshold
        image = load_image(args.image)
        detections = tk.detector.detect(image, parse_labels(args.labels), threshold=threshold)
        for d in detections:
            box = ", ".join(f"{v:.0f}" for v in d.box)
            print(f"{d.score:.2f}  {d.label:<20} [{box}]")
        if not detections:
            print("Nothing found above the threshold.")
        if args.out:
            draw_detections(image, detections).save(args.out)
            print(f"Saved {args.out}")

    elif args.command == "ask":
        for answer, score in tk.vqa.ask(args.image, args.question):
            print(f"{score:6.1%}  {answer}")

    elif args.command == "search":
        folder = args.folder or tk.settings.images_dir
        if not tk.index.build(folder):
            print(f"No images found in '{folder}'.", file=sys.stderr)
            return 1
        for path, score in tk.index.search_text(args.query, args.k):
            print(f"{score:.3f}  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
