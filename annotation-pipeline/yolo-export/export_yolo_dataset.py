#!/usr/bin/env python3
"""
MASTER PIPELINE — CVAT video annotation workflow (menu-driven)

Combines, in one script:
  - sample_balanced_frames.py   -> "smart" class-balanced frame sampling
  - list_annotated_frames.py    -> simple "all annotated frames" listing (folded into option logic)
  - extract_hevc_frames.py -> HEVC-safe frame extraction (methods A/B/C)
  - convert_cvat_xml_to_yolo.py  -> CVAT XML -> YOLO label conversion
  - rename_label_files.py   -> NO LONGER NEEDED: labels are written with the correct
                        "<video_name>_<frame>.txt" name directly, matching the
                        image filenames in original/ and annotated/.

For a given video, produces:

    output/<video_name>/
        original/    raw extracted frames (unannotated)
        labels/      YOLO .txt labels generated from the CVAT XML
        annotated/   frames with boxes drawn FROM THE LABELS (not the XML)

Folder layout expected next to this script (edit the CONFIG section if yours
differs, e.g. if it's /Videos, /Frames, /XML, /Output at the filesystem root):

    videos/<video_name>.<ext>
    frames/<video_name>.txt        (optional - one frame number per line)
    xml/<video_name>.xml           (or pick any .xml from the list)
    output/<video_name>/...        (created automatically)

Requirements: opencv-python (cv2). ffmpeg binary on PATH for methods A and C.
"""

import os
import sys
import random
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# ════════════════════════════ CONFIG ═══════════════════════════════════════
# Edit these if your folders aren't siblings of this script.
ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "videos"
FRAMES_DIR = ROOT / "frames"
XML_DIR    = ROOT / "xml"
OUTPUT_DIR = ROOT / "output"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

# class name (lowercase) -> YOLO class id
LABEL_MAP = {
    "car":           0,
    "bus":           1,
    "hcv":           2,
    "lcv":           3,
    "two-wheeler":   4,
    "three-wheeler": 5,
    "pedestrian":    6,
}
ID_TO_LABEL = {v: k.upper() for k, v in LABEL_MAP.items()}

# only used for the "smart class-balanced sample" frame-list option
CLASS_WEIGHTS = {
    "PEDESTRIAN": 10,
    "HCV": 8,
    "LCV": 6,
    "BUS": 10,
    "THREE-WHEELER": 4,
    "TWO-WHEELER": 2,
    "CAR": 1,
}

random.seed(42)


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


def ensure_dirs(video_name: str):
    base = OUTPUT_DIR / video_name
    original = base / "original"
    labels = base / "labels"
    annotated = base / "annotated"
    for d in (original, labels, annotated):
        d.mkdir(parents=True, exist_ok=True)
    return base, original, labels, annotated


def get_video_frame_count(video_path: Path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def get_video_dimensions(video_path: Path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return w, h


def choose_xml_file(video_name: str):
    default = XML_DIR / f"{video_name}.xml"
    if default.exists():
        ans = input(f"Use {default.name} as the annotation file? [Y/n]: ").strip().lower()
        if ans in ("", "y", "yes"):
            return default
    xml_files = list_files(XML_DIR, {".xml"})
    if not xml_files:
        print(f"❌ No XML files found in {XML_DIR}")
        return None
    print("Select annotation XML file:")
    return choose_from_list(xml_files, "Select XML")


# ════════════════════ FRAME LIST GENERATION (3 ways) ═══════════════════════

def load_frame_list(path: Path):
    with open(path) as f:
        return sorted({int(line.strip()) for line in f if line.strip()})


def save_frame_list(frames, path: Path):
    with open(path, "w") as f:
        for fr in sorted(frames):
            f.write(f"{fr}\n")


def random_sample_frames(total_frames: int, n: int, min_gap: int):
    """Randomly sample n frame indices, keeping >= min_gap frames between
    any two picks (so the selection is spread out / non-continuous)."""
    if n <= 0 or total_frames <= 0:
        return []
    max_possible = total_frames // max(min_gap, 1)
    if n > max_possible:
        print(f"⚠️  {n} frames with a gap of {min_gap} won't fit in {total_frames} frames.")
        print(f"    Reducing to the max that fits: {max_possible}")
        n = max_possible

    selected = []
    blocked = set()
    candidates = list(range(total_frames))
    random.shuffle(candidates)

    for fr in candidates:
        if len(selected) >= n:
            break
        if fr in blocked:
            continue
        selected.append(fr)
        for f in range(fr - min_gap, fr + min_gap + 1):
            blocked.add(f)

    return sorted(selected)


def parse_xml_frame_classes(xml_path: Path):
    """frame -> set(labels present in that frame), ignoring 'outside' boxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frame_classes = defaultdict(set)
    for track in root.findall("track"):
        label = track.get("label", "").upper()
        for box in track.findall("box"):
            if box.get("outside") != "0":
                continue
            frame = int(box.get("frame"))
            frame_classes[frame].add(label)
    return frame_classes


def smart_balanced_sample(xml_path: Path, target_frames: int, min_gap: int):
    """Class-balanced sampling, same idea as sample_balanced_frames.py: prioritise rare
    classes first (by weight), then fill the rest with whatever's left."""
    frame_classes = parse_xml_frame_classes(xml_path)
    if not frame_classes:
        print("❌ No annotated frames found in this XML.")
        return []

    frames_by_class = defaultdict(list)
    for frame, classes in frame_classes.items():
        for cls in classes:
            frames_by_class[cls].append(frame)
    for cls in frames_by_class:
        random.shuffle(frames_by_class[cls])

    priority_classes = sorted(CLASS_WEIGHTS, key=lambda c: -CLASS_WEIGHTS[c])
    present_classes = [c for c in priority_classes if c in frames_by_class]
    total_weight = sum(CLASS_WEIGHTS[c] for c in present_classes) or 1
    quotas = {c: max(1, int(target_frames * CLASS_WEIGHTS[c] / total_weight)) for c in present_classes}

    selected = set()
    blocked = set()

    for cls in present_classes:
        count = 0
        for frame in frames_by_class.get(cls, []):
            if count >= quotas[cls]:
                break
            if frame in blocked:
                continue
            selected.add(frame)
            count += 1
            for f in range(frame - min_gap, frame + min_gap + 1):
                blocked.add(f)

    remaining = list(frame_classes.keys())
    random.shuffle(remaining)
    for frame in remaining:
        if len(selected) >= target_frames:
            break
        if frame in blocked:
            continue
        selected.add(frame)
        for f in range(frame - min_gap, frame + min_gap + 1):
            blocked.add(f)

    return sorted(selected)


def menu_build_frame_list(video_name: str, video_path: Path):
    print("\nHow do you want to select frames?")
    print("  [1] Use existing frames/<video_name>.txt")
    print("  [2] Randomly sample N frames from the video (spread out, non-continuous)")
    print("  [3] Smart class-balanced sample from the XML (rare classes prioritised)")
    choice = input("Choice [1/2/3]: ").strip()

    if choice == "1":
        frame_file = FRAMES_DIR / f"{video_name}.txt"
        if not frame_file.exists():
            print(f"❌ {frame_file} not found.")
            return None
        frames = load_frame_list(frame_file)
        print(f"✅ Loaded {len(frames)} frames from {frame_file}")
        return frames

    elif choice == "2":
        total = get_video_frame_count(video_path)
        print(f"Video has {total} total frames.")
        n = int(input("How many frames to sample? ").strip())
        min_gap = int(input("Minimum gap between frames [default 20]: ").strip() or 20)
        frames = random_sample_frames(total, n, min_gap)
        out_path = FRAMES_DIR / f"{video_name}_random.txt"
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        save_frame_list(frames, out_path)
        print(f"✅ Saved {len(frames)} sampled frames to {out_path}")
        return frames

    elif choice == "3":
        xml_path = choose_xml_file(video_name)
        if xml_path is None:
            return None
        target = int(input("Target number of frames [default 700]: ").strip() or 700)
        min_gap = int(input("Minimum gap between frames [default 20]: ").strip() or 20)
        frames = smart_balanced_sample(xml_path, target, min_gap)
        out_path = FRAMES_DIR / f"{video_name}_balanced.txt"
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        save_frame_list(frames, out_path)
        print(f"✅ Saved {len(frames)} sampled frames to {out_path}")
        return frames

    else:
        print("Invalid choice.")
        return None


# ════════════════════ STEP 1: VIDEO -> ORIGINAL FRAMES ═════════════════════

def extract_original_frames(video_path: Path, frames, original_dir: Path, method="B"):
    """Extract the listed frame numbers (unannotated) into original_dir."""
    import cv2
    video_name = video_path.stem
    frames = sorted(frames)
    if not frames:
        return 0

    if method == "C":
        # ffmpeg direct extraction by timestamp — fast, but seek accuracy
        # depends on ffmpeg's keyframe handling for the given codec.
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        saved = 0
        for frame_num in frames:
            timestamp = frame_num / fps
            filename = f"{video_name}_{frame_num:06d}.jpg"
            out_path = original_dir / filename
            cmd = ["ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path),
                   "-frames:v", "1", "-q:v", "1", str(out_path)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0 or not out_path.exists():
                print(f"  ❌ Frame {frame_num} failed: {result.stderr[-200:]}")
                continue
            saved += 1
            print(f"  ✅ [{saved}/{len(frames)}] Frame {frame_num} (t={timestamp:.3f}s) saved")
        return saved

    elif method == "A":
        # Transcode to an intra-only (every-frame-is-a-keyframe) video, then
        # seek freely on that copy. Best fix for HEVC B-frame seek corruption.
        transcoded = video_path.parent / f"{video_name}_keyframes.mp4"
        if not transcoded.exists():
            print(f"Transcoding {video_path.name} -> {transcoded.name} (one-time, can take a while)...")
            cmd = ["ffmpeg", "-y", "-i", str(video_path), "-c:v", "libx264",
                   "-x264-params", "keyint=1:scenecut=0", "-crf", "0", "-an", str(transcoded)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print("ffmpeg transcode failed, falling back to sequential decode (method B).")
                return extract_original_frames(video_path, frames, original_dir, method="B")
        cap = cv2.VideoCapture(str(transcoded))
        saved = 0
        for frame_num in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                print(f"  ❌ Frame {frame_num}: failed to read")
                continue
            filename = f"{video_name}_{frame_num:06d}.jpg"
            cv2.imwrite(str(original_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
            print(f"  ✅ [{saved}/{len(frames)}] Frame {frame_num} saved")
        cap.release()
        return saved

    else:
        # Method B (default): sequential decode, never seeks. Slower but
        # works correctly on every codec, including HEVC with B-frames.
        target_set = set(frames)
        last_needed = max(frames)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Cannot open {video_path}")
            return 0
        saved = 0
        frame_num = 0
        while frame_num <= last_needed:
            ret, frame = cap.read()
            if not ret:
                print(f"Video ended early at frame {frame_num}")
                break
            if frame_num in target_set:
                filename = f"{video_name}_{frame_num:06d}.jpg"
                cv2.imwrite(str(original_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
                print(f"  ✅ [{saved}/{len(frames)}] Frame {frame_num} saved", flush=True)
            frame_num += 1
        cap.release()
        return saved


# ════════════════ STEP 2: XML -> YOLO LABELS (selected frames only) ════════

def pixel_to_yolo(xtl, ytl, xbr, ybr, img_w, img_h):
    cx = (xtl + xbr) / 2.0 / img_w
    cy = (ytl + ybr) / 2.0 / img_h
    w = (xbr - xtl) / img_w
    h = (ybr - ytl) / img_h
    return cx, cy, w, h


def generate_labels(xml_path: Path, frames, video_name: str, labels_dir: Path, img_w: float, img_h: float):
    """Writes one '<video_name>_<frame>.txt' YOLO label file per selected
    frame (empty file if that frame has no boxes — a valid YOLO 'background'
    label). Only frames in `frames` are written, matching original/."""
    print(f"Parsing {xml_path.name} ...")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    frame_set = set(frames)
    frame_data = defaultdict(list)
    skipped_labels = set()
    total_boxes = 0

    for track in root.findall("track"):
        label = track.attrib.get("label", "").strip().lower()
        class_id = LABEL_MAP.get(label)
        if class_id is None:
            skipped_labels.add(track.attrib.get("label", "?"))
            continue
        for box in track.findall("box"):
            if box.attrib.get("outside", "0") == "1":
                continue
            frame = int(box.attrib["frame"])
            if frame not in frame_set:
                continue
            xtl, ytl = float(box.attrib["xtl"]), float(box.attrib["ytl"])
            xbr, ybr = float(box.attrib["xbr"]), float(box.attrib["ybr"])
            cx, cy, w, h = pixel_to_yolo(xtl, ytl, xbr, ybr, img_w, img_h)
            frame_data[frame].append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            total_boxes += 1

    written = 0
    for frame in frames:
        filename = f"{video_name}_{frame:06d}.txt"
        lines = frame_data.get(frame, [])
        with open(labels_dir / filename, "w") as f:
            if lines:
                f.write("\n".join(lines) + "\n")
        written += 1

    if skipped_labels:
        print(f"⚠️  Unknown labels skipped: {skipped_labels}")
    print(f"✅ Wrote {written} label files ({len(frame_data)} contain boxes, "
          f"{total_boxes} boxes total) to {labels_dir}")


# ════════════════ STEP 3: LABELS -> ANNOTATED IMAGES ═══════════════════════

def draw_from_yolo_label(image, label_path: Path):
    import cv2
    if not label_path.exists():
        return image
    h_img, w_img = image.shape[:2]
    annotated = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale, font_thickness, color = 0.5, 1, (0, 255, 0)

    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            label = ID_TO_LABEL.get(class_id, str(class_id))

            x1 = int((cx - w / 2) * w_img)
            y1 = int((cy - h / 2) * h_img)
            x2 = int((cx + w / 2) * w_img)
            y2 = int((cy + h / 2) * h_img)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4), font, font_scale, (0, 0, 0), font_thickness)

    return annotated


def generate_annotated_images(original_dir: Path, labels_dir: Path, annotated_dir: Path):
    """Draws boxes using the YOLO label files (NOT the XML) on top of the
    already-extracted original images, one-to-one by filename stem."""
    import cv2
    images = sorted(original_dir.glob("*.jpg"))
    if not images:
        print(f"❌ No images found in {original_dir}")
        return 0
    saved = 0
    for img_path in images:
        label_path = labels_dir / (img_path.stem + ".txt")
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ❌ Could not read {img_path}")
            continue
        annotated = draw_from_yolo_label(image, label_path)
        cv2.imwrite(str(annotated_dir / img_path.name), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
    print(f"✅ Saved {saved} annotated images to {annotated_dir}")
    return saved


# ════════════════════════════ ORCHESTRATION ════════════════════════════════

def pick_video():
    videos = list_files(VIDEOS_DIR, VIDEO_EXTS)
    if not videos:
        print(f"❌ No videos found in {VIDEOS_DIR}")
        return None
    print("Select a video:")
    return choose_from_list(videos, "Select video")


def run_full_pipeline():
    video_path = pick_video()
    if video_path is None:
        return
    video_name = video_path.stem

    frames = menu_build_frame_list(video_name, video_path)
    if not frames:
        print("❌ No frames selected, aborting.")
        return

    xml_path = choose_xml_file(video_name)
    if xml_path is None:
        return

    print("\nFrame extraction method:")
    print("  [A] Transcode to keyframe-only video first (best fix for HEVC B-frame corruption, slow one-time cost)")
    print("  [B] Sequential decode (safe on any codec — default, recommended)")
    print("  [C] ffmpeg direct extract by timestamp (fastest, slightly less frame-accurate)")
    method = (input("Choice [A/B/C, default B]: ").strip().upper() or "B")
    if method not in ("A", "B", "C"):
        method = "B"

    base, original_dir, labels_dir, annotated_dir = ensure_dirs(video_name)
    print(f"\n📂 Output directory: {base}")

    img_w, img_h = get_video_dimensions(video_path)
    print(f"Video resolution: {int(img_w)}x{int(img_h)}")

    print("\n[1/3] Extracting original frames...")
    extract_original_frames(video_path, frames, original_dir, method=method)

    print("\n[2/3] Generating YOLO labels from XML...")
    generate_labels(xml_path, frames, video_name, labels_dir, img_w, img_h)

    print("\n[3/3] Drawing annotated images from labels...")
    generate_annotated_images(original_dir, labels_dir, annotated_dir)

    print(f"\n✅ Pipeline complete for '{video_name}'.")
    print(f"   {original_dir}  - raw extracted frames")
    print(f"   {labels_dir}    - YOLO label .txt files")
    print(f"   {annotated_dir} - frames with boxes drawn from labels")


def run_frame_list_only():
    video_path = pick_video()
    if video_path is None:
        return
    menu_build_frame_list(video_path.stem, video_path)


def run_extract_only():
    video_path = pick_video()
    if video_path is None:
        return
    video_name = video_path.stem
    frame_file = FRAMES_DIR / f"{video_name}.txt"
    if not frame_file.exists():
        print(f"❌ {frame_file} not found. Generate a frame list first (menu option 2).")
        return
    frames = load_frame_list(frame_file)
    _, original_dir, _, _ = ensure_dirs(video_name)
    method = (input("Method [A/B/C, default B]: ").strip().upper() or "B")
    extract_original_frames(video_path, frames, original_dir, method=method)


def run_labels_only():
    video_path = pick_video()
    if video_path is None:
        return
    video_name = video_path.stem
    frame_file = FRAMES_DIR / f"{video_name}.txt"
    if not frame_file.exists():
        print(f"❌ {frame_file} not found.")
        return
    frames = load_frame_list(frame_file)
    xml_path = choose_xml_file(video_name)
    if xml_path is None:
        return
    img_w, img_h = get_video_dimensions(video_path)
    _, _, labels_dir, _ = ensure_dirs(video_name)
    generate_labels(xml_path, frames, video_name, labels_dir, img_w, img_h)


def run_annotate_only():
    video_path = pick_video()
    if video_path is None:
        return
    video_name = video_path.stem
    base, original_dir, labels_dir, annotated_dir = ensure_dirs(video_name)
    generate_annotated_images(original_dir, labels_dir, annotated_dir)


def main_menu():
    while True:
        print("\n" + "=" * 60)
        print("CVAT VIDEO ANNOTATION PIPELINE")
        print("=" * 60)
        print("  [1] Run full pipeline (extract + labels + annotate)")
        print("  [2] Generate / sample a frame list only")
        print("  [3] Extract original frames only (needs an existing frame list)")
        print("  [4] Generate YOLO labels only (needs frame list + XML)")
        print("  [5] Generate annotated images only (needs original/ + labels/)")
        print("  [0] Exit")
        choice = input("\nChoice: ").strip()

        if choice == "1":
            run_full_pipeline()
        elif choice == "2":
            run_frame_list_only()
        elif choice == "3":
            run_extract_only()
        elif choice == "4":
            run_labels_only()
        elif choice == "5":
            run_annotate_only()
        elif choice == "0":
            print("Bye!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main_menu()