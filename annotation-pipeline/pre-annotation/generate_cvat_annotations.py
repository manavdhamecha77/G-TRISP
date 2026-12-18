#!/usr/bin/env python3
"""
MASTER PRE-ANNOTATION PIPELINE — menu-driven (CVAT XML only, no Excel/CSV)

Samples frames from a video, runs a YOLO model over them, and writes:

    results/frames/<video_name>.txt   — sampled frame numbers (one per line)
    results/cvat/<video_name>.xml     — CVAT 1.1 "Images"-task XML with the
                                          model's detections as boxes

That XML references images named "<video_name>_<frame:06d>.jpg". To get the
actual image files for uploading to CVAT, extract exactly those frames — e.g.
with export_yolo_dataset.py's "extract original frames only" option pointed at
the frames.txt this script writes — so filenames line up exactly.

Folder layout expected next to this script (edit the CONFIG section below
if yours differs):

    videos/<video_name>.<ext>
    models/<model_name>.pt
    results/frames/...     (created automatically)
    results/cvat/...       (created automatically)

Requirements: opencv-python, ultralytics. (numpy/tqdm come with ultralytics.)
"""

import os
import random
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import cv2

logging.getLogger("ultralytics").setLevel(logging.ERROR)

# ════════════════════════════ CONFIG ═══════════════════════════════════════
ROOT = Path(__file__).resolve().parent
VIDEOS_DIR  = ROOT / "videos"
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FRAMES_DIR  = RESULTS_DIR / "frames"
CVAT_DIR    = RESULTS_DIR / "cvat"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
MODEL_EXTS = {".pt"}

# Detection defaults — used unless you choose to override them in the menu.
DEFAULTS = {
    "n_frames":       150,
    "jitter_ratio":   0.4,
    "random_seed":    42,
    "conf":           0.45,
    "iou":            0.20,
    "line_thickness": 2,
    "font_scale":     0.42,
}

# Labels silently dropped from the output (declared in CVAT but never
# produced by these detection models — add/remove names as needed).
SKIP_LABELS = {"Pedestrian"}

# Always declared in the CVAT XML <labels> block so CVAT never rejects the
# file, even on a run that happens to produce zero boxes for one of them.
ALL_CVAT_LABELS = ["Bus", "Car", "HCV", "LCV", "Pedestrian", "Three-wheeler", "Two-wheeler"]

# Raw model class name -> target CVAT label. Add more named maps as needed;
# they show up automatically in the menu.
LABEL_MAPS = {
    "BMD-45": {
        "Hatchback": "Car", "Sedan": "Car", "SUV": "Car", "MUV": "Car", "Van": "Car",
        "Truck": "HCV", "Tempo-traveller": "HCV",
        "Bus": "Bus", "Mini-bus": "Bus",
        "Three-wheeler": "Three-wheeler",
        "Two-wheeler": "Two-wheeler", "Bicycle": "Two-wheeler",
        "LCV": "LCV",
    },
    "UVH-26": {
        "Hatchback": "Car", "Sedan": "Car", "SUV": "Car", "MUV": "Car", "Van": "Car",
        "Truck": "HCV", "Tempo-traveller": "HCV",
        "Bus": "Bus", "Mini-bus": "Bus",
        "Three-wheeler": "Three-wheeler",
        "Two-wheeler": "Two-wheeler", "Bicycle": "Two-wheeler",
        "LCV": "LCV",
    },
}

CLASS_COLORS = {
    "Car": (0, 255, 0), "HCV": (0, 0, 255), "Three-wheeler": (255, 255, 0),
    "Two-wheeler": (128, 0, 255), "Bus": (0, 165, 255), "LCV": (255, 0, 0),
    "Pedestrian": (0, 255, 255),
}


def color_for(label):
    return CLASS_COLORS.get(label, (180, 180, 60))


# ════════════════════════════ SMALL HELPERS ════════════════════════════════

def list_files(directory: Path, exts=None):
    if not directory.exists():
        return []
    files = sorted(p for p in directory.iterdir() if p.is_file())
    if exts:
        files = [f for f in files if f.suffix.lower() in exts]
    return files


def choose_from_list(items, prompt="Select"):
    if not items:
        return None
    for i, item in enumerate(items, 1):
        print(f"  [{i}] {item.name}")
    while True:
        sel = input(f"{prompt} (number): ").strip()
        if sel.isdigit() and 1 <= int(sel) <= len(items):
            return items[int(sel) - 1]
        print("Invalid selection, try again.")


def prompt_with_default(label, default, cast=float):
    raw = input(f"{label} [default {default}]: ").strip()
    return cast(raw) if raw else default


def ensure_dirs():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    CVAT_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════ VIDEO HELPERS ════════════════════════════════

def open_video(path: Path):
    """Prefer the FFmpeg backend: on Windows, MSMF/DirectShow can silently
    decode some videos at the wrong resolution (e.g. a letterboxed 640x480
    instead of the real 1920x1080), which would make every CVAT box
    coordinate wrong. Falls through to other backends if FFmpeg can't open it."""
    if os.name == "nt":
        backends = [cv2.CAP_FFMPEG, cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_FFMPEG, cv2.CAP_ANY]
    for api in backends:
        cap = cv2.VideoCapture(str(path), api)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return cap
            cap.release()
    return None


def get_video_meta(path: Path) -> dict:
    cap = open_video(path)
    if cap is None:
        raise IOError(f"Cannot open video: {path}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta


# ════════════════════════════ FRAME SAMPLING ═══════════════════════════════

def sample_frame_indices(total_frames: int, n: int, jitter_ratio: float, seed):
    """Evenly spreads n frames across the whole video, with a bit of
    randomness inside each bucket (jitter_ratio) so picks aren't perfectly
    periodic but also never bunch up. Skips the last few frames (often
    unreadable at the very end of a clip)."""
    if n >= total_frames:
        return list(range(total_frames))

    rng = random.Random(seed)
    interval = total_frames / n
    half_jitter = (interval / 2) * jitter_ratio

    indices = []
    for i in range(n):
        midpoint = interval * i + interval / 2
        lo = max(interval * i, midpoint - half_jitter)
        hi = min(interval * (i + 1), midpoint + half_jitter)
        idx = int(rng.uniform(lo, hi))
        idx = max(0, min(total_frames - 1, idx))
        indices.append(idx)

    indices = sorted(set(indices))
    safe_end = max(0, total_frames - 5)
    indices = [i for i in indices if i < safe_end]
    return indices


def save_frame_list(frames, path: Path):
    with open(path, "w") as f:
        for fr in sorted(frames):
            f.write(f"{fr}\n")


# ════════════════════════════ DETECTION ════════════════════════════════════

def draw_detections(frame, detections, cfg):
    """Draws boxes + label/confidence text — used only for the optional
    visual-preview images, never for the CVAT XML itself."""
    ann = frame.copy()
    lw, fs = cfg["line_thickness"], cfg["font_scale"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
        color = color_for(det["label"])
        cv2.rectangle(ann, (x1, y1), (x2, y2), color, lw)
        txt = f"{det['label']} {det['conf']:.2f}"
        (tw, th), bl = cv2.getTextSize(txt, font, fs, 1)
        ty = max(th + 4, y1 - 6)
        cv2.rectangle(ann, (x1, ty - th - bl - 4), (x1 + tw + 4, ty + bl - 2), color, -1)
        cv2.putText(ann, txt, (x1 + 2, ty - 2), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return ann


def inspect_model(model_path: Path):
    """Prints the model's raw class indices/names so you can pick (or sanity
    check) the right label map before committing to a full run."""
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    print(f"\nRaw model.names for [{model_path.name}] — verify against the expected class list:")
    for idx, name in sorted(model.model.names.items()):
        print(f"  {idx:3d} → {name}")
    return model


def run_detection_pipeline(video_path: Path, model_path: Path, label_map: dict,
                            cfg: dict, preview_dir: Path | None = None):
    """Samples frames, runs the model on each. Returns (frame_indices, records, meta).
    record = {frame_index, frame_name, label, conf, x1, y1, x2, y2}
    """
    from ultralytics import YOLO
    from tqdm import tqdm

    meta = get_video_meta(video_path)
    frame_indices = sample_frame_indices(meta["total"], cfg["n_frames"], cfg["jitter_ratio"], cfg["random_seed"])
    print(f"Video: {video_path.name}  |  total frames: {meta['total']}")
    print(f"Sampling {len(frame_indices)} frames (requested {cfg['n_frames']})")

    model = YOLO(str(model_path))
    cap = open_video(video_path)
    if cap is None:
        raise IOError(f"Cannot open: {video_path}")

    video_name = video_path.stem
    idx_set = set(frame_indices)
    records = []
    global_frame = 0
    sampled_count = 0

    with tqdm(total=len(frame_indices), desc="Sampling + Detection") as pbar:
        while sampled_count < len(frame_indices):
            ret, frame = cap.read()
            if not ret:
                break
            if global_frame not in idx_set:
                global_frame += 1
                continue

            results = model.predict(frame, conf=cfg["conf"], iou=cfg["iou"], verbose=False)
            result = results[0]
            frame_name = f"{video_name}_{global_frame:06d}.jpg"
            detections = []

            if result.boxes is not None and len(result.boxes):
                boxes = result.boxes.xyxy.cpu().numpy()
                clss = result.boxes.cls.cpu().numpy().astype(int)
                confs = result.boxes.conf.cpu().numpy()
                for box, c_idx, score in zip(boxes, clss, confs):
                    x1, y1, x2, y2 = box
                    raw_label = model.model.names.get(int(c_idx), str(c_idx))
                    label = label_map.get(raw_label, raw_label)
                    if label in SKIP_LABELS:
                        continue
                    det = {
                        "frame_index": global_frame, "frame_name": frame_name,
                        "label": label, "conf": float(score),
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                    }
                    detections.append(det)
                    records.append(det)

            if preview_dir is not None:
                ann_frame = draw_detections(frame, detections, cfg)
                cv2.imwrite(str(preview_dir / frame_name), ann_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

            sampled_count += 1
            pbar.update(1)
            global_frame += 1

    cap.release()
    print(f"\nSampled {sampled_count} frames, {len(records)} detections total")
    return frame_indices, records, meta


# ════════════════════════════ CVAT XML BUILDER ═════════════════════════════

def build_cvat_image_xml(records, frame_indices, video_name, img_w, img_h,
                          xml_out_path: Path, task_name=None):
    """CVAT 1.1 'Images'-task XML: one <image> per sampled frame (even those
    with zero detections), with that frame's boxes nested inside."""
    task_name = task_name or video_name
    frame_records = defaultdict(list)
    for rec in records:
        frame_records[rec["frame_name"]].append(rec)

    for fr in frame_indices:
        frame_records.setdefault(f"{video_name}_{fr:06d}.jpg", [])

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(frame_records))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    ET.SubElement(task, "flipped").text = "False"
    ET.SubElement(task, "created").text = ""
    ET.SubElement(task, "updated").text = ""

    labels_el = ET.SubElement(task, "labels")
    for lname in ALL_CVAT_LABELS:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = lname
        ET.SubElement(label_el, "type").text = "rectangle"
        ET.SubElement(label_el, "attributes")

    segments = ET.SubElement(task, "segments")
    seg = ET.SubElement(segments, "segment")
    ET.SubElement(seg, "id").text = "0"
    ET.SubElement(seg, "start").text = "0"
    ET.SubElement(seg, "stop").text = str(max(0, len(frame_records) - 1))
    ET.SubElement(seg, "url").text = ""

    owner = ET.SubElement(task, "owner")
    ET.SubElement(owner, "username").text = ""
    ET.SubElement(owner, "email").text = ""

    orig_size = ET.SubElement(task, "original_size")
    ET.SubElement(orig_size, "width").text = str(img_w)
    ET.SubElement(orig_size, "height").text = str(img_h)

    ET.SubElement(meta, "dumped").text = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f+00:00")

    sorted_frames = sorted(frame_records.keys())
    for img_id, fname in enumerate(sorted_frames):
        img_el = ET.SubElement(root, "image", id=str(img_id), name=fname,
                                width=str(img_w), height=str(img_h))
        for det in frame_records[fname]:
            ET.SubElement(img_el, "box", label=det["label"],
                          xtl=f"{det['x1']:.2f}", ytl=f"{det['y1']:.2f}",
                          xbr=f"{det['x2']:.2f}", ybr=f"{det['y2']:.2f}",
                          occluded="0", z_order="0")

    try:
        ET.indent(root, space="  ", level=0)
    except AttributeError:
        pass

    xml_out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(str(xml_out_path), encoding="utf-8", xml_declaration=True)

    print(f"\n✅ CVAT XML saved → {xml_out_path}")
    print(f"   Images : {len(sorted_frames)}")
    print(f"   Boxes  : {len(records)}")


def validate_cvat_image_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    assert root.tag == "annotations", f"Unexpected root: {root.tag}"
    version = root.findtext("version")
    mode = root.findtext("meta/task/mode")
    size = root.findtext("meta/task/size")
    labels = [l.findtext("name") for l in root.findall("meta/task/labels/label")]
    images = root.findall("image")
    boxes = root.findall(".//box")
    print("\n── XML Validation ──────────────────────────")
    print(f"  Version  : {version}")
    print(f"  Mode     : {mode}")
    print(f"  Size     : {size}")
    print(f"  Labels   : {labels}")
    print(f"  <image>  : {len(images)}")
    print(f"  <box>    : {len(boxes)}")
    print("  Status   : PASSED ✓")


# ════════════════════════════ MENU / ORCHESTRATION ══════════════════════════

def pick_video():
    videos = list_files(VIDEOS_DIR, VIDEO_EXTS)
    if not videos:
        print(f"❌ No videos found in {VIDEOS_DIR}")
        return None
    print("Select a video:")
    return choose_from_list(videos, "Select video")


def pick_model():
    models = list_files(MODELS_DIR, MODEL_EXTS)
    if not models:
        print(f"❌ No .pt models found in {MODELS_DIR}")
        return None
    print("Select a model:")
    return choose_from_list(models, "Select model")


def pick_label_map():
    print("\nLabel maps available:")
    names = list(LABEL_MAPS.keys())
    for i, name in enumerate(names, 1):
        print(f"  [{i}] {name}")
    print(f"  [0] No mapping — use the model's raw class names as-is")
    sel = input("Select label map (number): ").strip()
    if sel == "0":
        return {}
    if sel.isdigit() and 1 <= int(sel) <= len(names):
        return LABEL_MAPS[names[int(sel) - 1]]
    print("Invalid choice, using no mapping.")
    return {}


def gather_config():
    print("\nUse default sampling/detection settings?")
    print(f"  n_frames={DEFAULTS['n_frames']}  jitter_ratio={DEFAULTS['jitter_ratio']}  "
          f"conf={DEFAULTS['conf']}  iou={DEFAULTS['iou']}  seed={DEFAULTS['random_seed']}")
    use_defaults = input("[Y/n]: ").strip().lower()
    cfg = dict(DEFAULTS)
    if use_defaults in ("n", "no"):
        cfg["n_frames"] = prompt_with_default("Number of frames to sample", DEFAULTS["n_frames"], int)
        cfg["jitter_ratio"] = prompt_with_default("Jitter ratio (0-1)", DEFAULTS["jitter_ratio"], float)
        cfg["conf"] = prompt_with_default("Confidence threshold", DEFAULTS["conf"], float)
        cfg["iou"] = prompt_with_default("IoU threshold", DEFAULTS["iou"], float)
        cfg["random_seed"] = prompt_with_default("Random seed", DEFAULTS["random_seed"], int)
    return cfg


def run_full_pipeline():
    video_path = pick_video()
    if video_path is None:
        return
    model_path = pick_model()
    if model_path is None:
        return

    inspect_model(model_path)
    label_map = pick_label_map()
    cfg = gather_config()

    save_preview = input("\nSave a few preview images with boxes drawn, for a visual sanity check? [y/N]: ").strip().lower()
    preview_dir = None
    if save_preview in ("y", "yes"):
        preview_dir = RESULTS_DIR / "Preview" / video_path.stem
        preview_dir.mkdir(parents=True, exist_ok=True)
        print(f"(Preview images, if any, will be saved to {preview_dir} — optional, not part of the CVAT upload)")

    ensure_dirs()
    frame_indices, records, meta = run_detection_pipeline(video_path, model_path, label_map, cfg, preview_dir)

    if not frame_indices:
        print("❌ No frames were sampled — aborting.")
        return

    video_name = video_path.stem
    frames_txt_path = FRAMES_DIR / f"{video_name}.txt"
    save_frame_list(frame_indices, frames_txt_path)
    print(f"✅ Frame list saved → {frames_txt_path}  ({len(frame_indices)} frames)")

    xml_out_path = CVAT_DIR / f"{video_name}.xml"
    build_cvat_image_xml(records, frame_indices, video_name, meta["width"], meta["height"],
                          xml_out_path, task_name=video_name)
    validate_cvat_image_xml(xml_out_path)

    print("\n══════════════════════════════════════════════")
    print("  PRE-ANNOTATION COMPLETE")
    print(f"  Video        → {video_path.name}")
    print(f"  Model        → {model_path.name}")
    print(f"  Frames file  → {frames_txt_path}")
    print(f"  CVAT XML     → {xml_out_path}")
    print("══════════════════════════════════════════════")
    print(f"""
Next steps
──────────
1. Extract the exact frames listed in {frames_txt_path.name} as images named
   "{video_name}_<frame:06d>.jpg" (e.g. via export_yolo_dataset.py's
   "extract original frames only" option, pointed at this frames.txt).
2. In CVAT: create a new task → type 'Images' → upload that image folder.
3. Actions → Upload annotations → format 'CVAT 1.1' → select {xml_out_path.name}.
4. Review/correct the pre-annotated boxes.
""")


def run_inspect_model_only():
    model_path = pick_model()
    if model_path is None:
        return
    inspect_model(model_path)


def main_menu():
    while True:
        print("\n" + "=" * 60)
        print("YOLO PRE-ANNOTATION PIPELINE  (CVAT XML output)")
        print("=" * 60)
        print("  [1] Run pre-annotation pipeline (sample + detect + frames.txt + CVAT XML)")
        print("  [2] Inspect a model's class names (verify before running)")
        print("  [0] Exit")
        choice = input("\nChoice: ").strip()

        if choice == "1":
            run_full_pipeline()
        elif choice == "2":
            run_inspect_model_only()
        elif choice == "0":
            print("Bye!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main_menu()