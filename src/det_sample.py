#!/usr/bin/env python3
"""Stage 1: 2D object detection on the extracted RGB frames with YOLOv8 (COCO).

Only COCO classes that correspond directly to a target class are kept:
    chair -> Chair, couch -> Couch, dining table -> Table, toilet -> WC
COCO has no bathtub or shelf class. Earlier versions guessed them from
"book", "bed" or "sink" boxes, which produced false objects, so they are
not mapped here.

Writes detections.json in the output folder: {rgb file name: [detection, ...]}.
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

CLASS_MAP = {"chair": "Chair", "couch": "Couch", "dining table": "Table", "toilet": "WC"}
COLORS = {"Chair": (0, 200, 0), "Couch": (255, 0, 0), "Table": (0, 200, 255), "WC": (255, 0, 255)}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def class_agnostic_nms(dets, thr):
    """Keep the most confident box where boxes of any class overlap above `thr`."""
    keep = []
    for d in sorted(dets, key=lambda d: d["confidence"], reverse=True):
        if all(iou(d["bbox"], k["bbox"]) < thr for k in keep):
            keep.append(d)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Folder produced by read_rosbag.py")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--model", default="yolov8m.pt", help="YOLOv8 weights")
    ap.add_argument("--confidence", type=float, default=0.4)
    ap.add_argument("--nms-iou", type=float, default=0.5, help="Cross-class NMS threshold per image")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-images", action="store_true", help="Also write annotated frames")
    args = ap.parse_args()

    inp, out = Path(args.input).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((inp / "frames.json").read_text())["frames"]
    paths = [inp / f["rgb"] for f in frames]
    print(f"[INFO] {len(paths)} frames, model {args.model}, conf {args.confidence}, device {args.device}")

    model = YOLO(args.model)
    results, counts = {}, {}
    for start in range(0, len(paths), args.batch):
        chunk = paths[start:start + args.batch]
        preds = model.predict([str(p) for p in chunk], conf=args.confidence,
                              device=args.device, verbose=False)
        for path, pred in zip(chunk, preds):
            dets = []
            for box in pred.boxes:
                name = CLASS_MAP.get(model.names[int(box.cls)])
                if name:
                    dets.append({"class": name, "confidence": round(float(box.conf), 4),
                                 "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
            dets = class_agnostic_nms(dets, args.nms_iou)
            results[path.name] = dets
            for d in dets:
                counts[d["class"]] = counts.get(d["class"], 0) + 1
            if args.save_images and dets:
                img = cv2.imread(str(path))
                for d in dets:
                    x1, y1, x2, y2 = map(int, d["bbox"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[d["class"]], 3)
                    cv2.putText(img, f"{d['class']} {d['confidence']:.2f}", (x1 + 4, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[d["class"]], 2)
                cv2.imwrite(str(out / f"detected_{path.stem}.jpg"), img)
        print(f"  {min(start + args.batch, len(paths))}/{len(paths)} frames")

    (out / "detections.json").write_text(json.dumps(results))
    print(f"[DONE] 2D detections per class: {counts} -> {out / 'detections.json'}")


if __name__ == "__main__":
    main()
