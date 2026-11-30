#!/usr/bin/env python3
"""Stage 1: 2D object detection on the extracted RGB frames.

Two detectors work together:

1. A closed-set COCO model (default YOLO26) detects Chair, Couch, Table and WC:
       chair -> Chair, couch -> Couch, dining table -> Table, toilet -> WC

2. An optional open-vocabulary model (default YOLOE prompt-free, with a
   built-in vocabulary of ~4.6k names) is used for two things:
   - Bathtub and Shelf, which COCO has no class for.
   - A second opinion on the COCO boxes. COCO only offers "chair" or
     "nothing" for objects such as camera tripods or drum stands, so their
     splayed legs are often called chairs. When the open-vocabulary model
     confidently names a COCO box as a known lookalike (e.g. "tripod",
     "easel"), the box gets a "lookalike" field. Boxes are NOT dropped here.
     On the office survey, YOLOE also called thin-legged white chairs
     "easel" or "ladder", so dropping boxes removed more real chairs than
     stands. localize_objects.py can drop whole objects by their share of
     lookalike sightings with --veto-share, which is off by default.

Writes in the output folder:
  detections.json  {rgb file name: [detection, ...]}
  ov_boxes.json    raw open-vocabulary boxes, to re-tune the rules without rerunning
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

COCO_MAP = {"chair": "Chair", "couch": "Couch", "dining table": "Table", "toilet": "WC"}

# Open-vocabulary names (YOLOE prompt-free vocabulary) that mean a target class.
OV_TARGETS = {
    "chair": "Chair", "armchair": "Chair", "office chair": "Chair", "computer chair": "Chair",
    "swivel chair": "Chair", "folding chair": "Chair", "rocking chair": "Chair",
    "couch": "Couch", "loveseat": "Couch",
    "table": "Table", "kitchen table": "Table", "round table": "Table", "side table": "Table",
    "glass table": "Table", "cocktail table": "Table", "dinning table": "Table",
    "office desk": "Table", "computer desk": "Table", "writing desk": "Table",
    "toilet bowl": "WC", "toilet seat": "WC",
    "bath": "Bathtub", "tub": "Bathtub", "jacuzzi": "Bathtub",
    "shelf": "Shelf", "bookshelf": "Shelf", "bookcase": "Shelf", "shelve": "Shelf",
}
OV_ONLY = {"Bathtub", "Shelf"}  # classes taken from the open-vocabulary model

# Objects that COCO models mistake for chairs (splayed legs, stands, frames).
# Only these names can veto a COCO box. An open-ended veto ("any other name")
# was tried and removed real WCs, because the vocabulary also contains
# synonyms and material words such as "potty", "throne" and "porcelain".
LOOKALIKES = {"tripod", "easel", "flipchart", "coatrack", "hanger", "cymbal", "drum", "microphone",
              "lamp", "stationary bicycle", "treadmill", "bicycle", "camera", "video camera",
              "vacuum", "fan", "mechanical fan", "ladder", "speaker", "sculpture", "bronze sculpture",
              "statue", "mannequin", "guitar", "piano"}

COLORS = {"Chair": (0, 200, 0), "Couch": (255, 0, 0), "Table": (0, 200, 255), "WC": (255, 0, 255),
          "Bathtub": (255, 200, 0), "Shelf": (0, 100, 255)}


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


def boxes_of(pred, names):
    return [(names[int(b.cls)], float(b.conf), [float(v) for v in b.xyxy[0].tolist()]) for b in pred.boxes]


def lookalike_of(det, ov_boxes, args):
    """Return (label, confidence) of a known lookalike contradicting a COCO box, or None."""
    overlapping = [(n, c) for n, c, bb in ov_boxes if iou(det["bbox"], bb) >= args.veto_iou]
    agree = [c for n, c in overlapping if OV_TARGETS.get(n) == det["class"]]
    if agree and max(agree) >= args.agree_conf:
        return None
    other = [(n, c) for n, c in overlapping if n in LOOKALIKES and c >= args.veto_conf]
    return max(other, key=lambda t: t[1]) if other else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Folder produced by read_rosbag.py")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--model", default="yolo26m.pt", help="Closed-set COCO weights")
    ap.add_argument("--open-vocab", default="yoloe-11l-seg-pf.pt",
                    help="Prompt-free open-vocabulary weights, or 'none' to disable")
    ap.add_argument("--confidence", type=float, default=0.4, help="COCO detection threshold")
    ap.add_argument("--ov-confidence", type=float, default=0.2, help="Bathtub/Shelf threshold")
    ap.add_argument("--veto-conf", type=float, default=0.5, help="Min confidence of a lookalike label")
    ap.add_argument("--veto-iou", type=float, default=0.5)
    ap.add_argument("--agree-conf", type=float, default=0.15,
                    help="An agreeing open-vocabulary label above this prevents a veto")
    ap.add_argument("--nms-iou", type=float, default=0.5, help="Cross-class NMS threshold per image")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-images", action="store_true", help="Also write annotated frames")
    args = ap.parse_args()

    inp, out = Path(args.input).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((inp / "frames.json").read_text())["frames"]
    paths = [inp / f["rgb"] for f in frames]
    use_ov = args.open_vocab.lower() != "none"
    print(f"[INFO] {len(paths)} frames, model {args.model}, open-vocab {args.open_vocab if use_ov else 'off'}")

    model = YOLO(args.model)
    ov = YOLO(args.open_vocab) if use_ov else None
    results, counts, veto_counts, raw_ov = {}, {}, {}, {}
    for start in range(0, len(paths), args.batch):
        chunk = [str(p) for p in paths[start:start + args.batch]]
        preds = model.predict(chunk, conf=args.confidence, device=args.device, verbose=False)
        ov_preds = (ov.predict(chunk, conf=min(args.ov_confidence, args.agree_conf), device=args.device, verbose=False)
                    if ov else [None] * len(chunk))
        for path, pred, ov_pred in zip(map(Path, chunk), preds, ov_preds):
            dets = []
            for name, conf, bb in boxes_of(pred, model.names):
                if name in COCO_MAP:
                    dets.append({"class": COCO_MAP[name], "confidence": round(conf, 4),
                                 "bbox": [round(v, 1) for v in bb], "source": Path(args.model).stem})
            if ov_pred is not None:
                ov_boxes = boxes_of(ov_pred, ov.names)
                raw_ov[path.name] = [[n, round(c, 3), [round(v, 1) for v in bb]] for n, c, bb in ov_boxes]
                for d in dets:
                    hit = lookalike_of(d, ov_boxes, args)
                    if hit:
                        d["lookalike"] = [hit[0], round(hit[1], 3)]
                        veto_counts[hit[0]] = veto_counts.get(hit[0], 0) + 1
                for name, conf, bb in ov_boxes:
                    cls = OV_TARGETS.get(name)
                    if cls in OV_ONLY and conf >= args.ov_confidence:
                        dets.append({"class": cls, "confidence": round(conf, 4), "bbox": [round(v, 1) for v in bb],
                                     "source": Path(args.open_vocab).stem, "label": name})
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
                    if d.get("lookalike"):
                        cv2.putText(img, f"lookalike: {d['lookalike'][0]}", (x1 + 4, y2 - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imwrite(str(out / f"detected_{path.stem}.jpg"), img)
        print(f"  {min(start + args.batch, len(paths))}/{len(paths)} frames", flush=True)

    (out / "detections.json").write_text(json.dumps(results))
    if raw_ov:
        (out / "ov_boxes.json").write_text(json.dumps(raw_ov))
    print(f"[DONE] 2D detections per class: {counts}")
    print(f"[DONE] boxes flagged as lookalikes: {dict(sorted(veto_counts.items(), key=lambda t: -t[1]))}")


if __name__ == "__main__":
    main()
