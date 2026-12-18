#!/usr/bin/env python3
"""
MASTER REVIEW-CLIP PIPELINE — menu-driven

Bridges generate_cvat_annotations.py's sparse pre-annotation output and CVAT.

CVAT actually uses two different XML schemas depending on task type:
  - "Images" task  -> <image name=...><box .../></image>     (what
                       generate_cvat_annotations.py already writes)
  - "Video"  task  -> <track label=...><box frame=N .../></track>
                       — even independent, untracked per-frame boxes get
                       exported as "single-frame tracks" (one keyframe box,
                       then a terminator box with outside="1" right after).

So uploading your sparse frames as an actual short VIDEO (instead of N loose
images) means re-indexing every box's frame number to the new clip's local
0..N-1 numbering, and converting to the track schema above. That's the
[Forward] step. After you review/correct it in CVAT and export, the [Reverse]
step maps every box back to its ORIGINAL frame number, so the result drops
straight into export_yolo_dataset.py for the final naming you want:
"<video_name>_<original_frame_no>".

  [Forward]  results/frames/<video_name>.txt + results/cvat/<video_name>.xml
             + videos/<video_name>.<ext>
                  -> results/clips/<video_name>_review.mp4   (upload this)
                     results/clips/<video_name>_review.xml   (and this)
                     results/clips/<video_name>_mapping.json (keep this!)

  [Reverse]  results/clips/<video_name>_mapping.json
             + your corrected CVAT export (drop it in results/clips/)
                  -> results/clips/<video_name>_final.xml
                     (track-format, ORIGINAL frame numbers — feed this +
                      the ORIGINAL video + ORIGINAL frames.txt into
                      export_yolo_dataset.py)

IMPORTANT caution about tracking: in CVAT, annotate new objects with
"Shape" (independent per frame), not "Track"/interpolation. The sampled
frames are NOT consecutive in time, so a CVAT-interpolated position between
two of them carries no real motion information — it would just be a straight
line drawn between two unrelated original frames, possibly thousands of
frames apart.

Requirements: opencv-python. ffmpeg binary on PATH.
"""

import os
import json
import shutil
import tempfile
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import cv2

# ════════════════════════════ CONFIG ═══════════════════════════════════════
ROOT = Path(__file__).resolve().parent
VIDEOS_DIR  = ROOT / "videos"
RESULTS_DIR = ROOT / "results"
FRAMES_DIR  = RESULTS_DIR / "frames"
CVAT_DIR    = RESULTS_DIR / "cvat"
CLIPS_DIR   = RESULTS_DIR / "clips"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DEFAULT_CLIP_FPS = 5

# Fallback label set if a review clip is built with no pre-annotation XML at all.
DEFAULT_LABELS = ["Bus", "Car", "HCV", "LCV", "Pedestrian", "Three-wheeler", "Two-wheeler"]

# Shape-bearing tags inside a <track> that carry a "frame" attribute.
SHAPE_TAGS = {"box", "polygon", "polyline", "points", "ellipse", "mask"}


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
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)


def load_frame_list(path: Path):
    with open(path) as f:
        return sorted({int(line.strip()) for line in f if line.strip()})


def save_json(obj, path: Path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


# ════════════════════════════ VIDEO HELPERS ════════════════════════════════

def open_video(path: Path):
    """Prefer the FFmpeg backend (see generate_cvat_annotations.py for why)."""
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


# ═══════════════════ FORWARD: build the short review clip ══════════════════

def parse_image_format_xml(xml_path: Path):
    """Reads generate_cvat_annotations.py's <image>-format XML.
    Returns ({frame_name: [{label,x1,y1,x2,y2}, ...]}, img_w, img_h)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    img_w = img_h = None
    records = defaultdict(list)
    for img_el in root.findall("image"):
        name = img_el.get("name")
        if img_w is None and img_el.get("width"):
            img_w, img_h = int(img_el.get("width")), int(img_el.get("height"))
        for box in img_el.findall("box"):
            records[name].append({
                "label": box.get("label"),
                "x1": float(box.get("xtl")), "y1": float(box.get("ytl")),
                "x2": float(box.get("xbr")), "y2": float(box.get("ybr")),
            })
    return records, img_w, img_h


def build_review_clip(video_path: Path, ordered_frames, out_mp4: Path, fps):
    """Sequentially decodes (HEVC-safe) the requested frame numbers, in
    order, into a temp image sequence, then encodes an all-keyframe H.264
    clip from it (so seeking inside CVAT itself is also corruption-free).

    Returns the list of ORIGINAL frame numbers that actually made it into
    the clip, in clip order — normally == ordered_frames, but trimmed if a
    frame failed to decode or the video ended early.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="reviewclip_"))
    successful = []
    try:
        idx_set = set(ordered_frames)
        cap = open_video(video_path)
        if cap is None:
            raise IOError(f"Cannot open {video_path}")
        last_needed = max(ordered_frames)
        frame_num = 0
        while frame_num <= last_needed:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_num in idx_set:
                local_idx = len(successful)
                ok = cv2.imwrite(str(tmp_dir / f"{local_idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if ok:
                    successful.append(frame_num)
            frame_num += 1
        cap.release()

        missing = sorted(set(ordered_frames) - set(successful))
        if missing:
            print(f"⚠️  {len(missing)} requested frame(s) could not be extracted "
                  f"(video ended early or a decode failed): {missing[:10]}{' ...' if len(missing) > 10 else ''}")
            print(f"    Continuing with the {len(successful)} frames that did extract; "
                  f"the mapping/XML will reflect only those.")

        if not successful:
            raise RuntimeError("No frames were extracted — aborting.")

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "%06d.jpg"),
            "-c:v", "libx264",
            "-x264-params", "keyint=1:scenecut=0",   # every frame a keyframe: safe seeking in CVAT too
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-2000:]}")

        print(f"✅ Review clip saved → {out_mp4}  ({len(successful)} frames @ {fps}fps, all-keyframe H.264)")
        return successful
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_track_xml(image_records, ordered_frames, video_name, img_w, img_h,
                     xml_out_path: Path, all_labels, task_name=None):
    """CVAT 'video task' (track-format) XML, using LOCAL frame indices
    0..N-1. Each detection becomes its own single-frame track: one keyframe
    box (outside='0') plus a terminator box one frame later (outside='1'),
    matching how CVAT itself exports independent per-frame shapes."""
    task_name = task_name or f"{video_name}_review"
    n_frames = len(ordered_frames)

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(n_frames)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    ET.SubElement(task, "flipped").text = "False"
    ET.SubElement(task, "created").text = ""
    ET.SubElement(task, "updated").text = ""

    labels_el = ET.SubElement(task, "labels")
    for lname in all_labels:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = lname
        ET.SubElement(label_el, "type").text = "rectangle"
        ET.SubElement(label_el, "attributes")

    segments = ET.SubElement(task, "segments")
    seg = ET.SubElement(segments, "segment")
    ET.SubElement(seg, "id").text = "0"
    ET.SubElement(seg, "start").text = "0"
    ET.SubElement(seg, "stop").text = str(max(0, n_frames - 1))
    ET.SubElement(seg, "url").text = ""

    owner = ET.SubElement(task, "owner")
    ET.SubElement(owner, "username").text = ""
    ET.SubElement(owner, "email").text = ""

    orig_size = ET.SubElement(task, "original_size")
    ET.SubElement(orig_size, "width").text = str(img_w)
    ET.SubElement(orig_size, "height").text = str(img_h)

    ET.SubElement(meta, "dumped").text = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f+00:00")

    track_id = 0
    for local_idx, orig_frame in enumerate(ordered_frames):
        frame_name = f"{video_name}_{orig_frame:06d}.jpg"
        for det in image_records.get(frame_name, []):
            track_el = ET.SubElement(root, "track", id=str(track_id), label=det["label"], source="auto")
            ET.SubElement(track_el, "box",
                          frame=str(local_idx), xtl=f"{det['x1']:.2f}", ytl=f"{det['y1']:.2f}",
                          xbr=f"{det['x2']:.2f}", ybr=f"{det['y2']:.2f}",
                          outside="0", occluded="0", keyframe="1")
            if local_idx + 1 < n_frames:
                ET.SubElement(track_el, "box",
                              frame=str(local_idx + 1), xtl=f"{det['x1']:.2f}", ytl=f"{det['y1']:.2f}",
                              xbr=f"{det['x2']:.2f}", ybr=f"{det['y2']:.2f}",
                              outside="1", occluded="0", keyframe="1")
            track_id += 1

    try:
        ET.indent(root, space="  ")
    except AttributeError:
        pass
    xml_out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(str(xml_out_path), encoding="utf-8", xml_declaration=True)
    print(f"✅ Review-clip CVAT XML saved → {xml_out_path}  ({track_id} tracks)")


def save_mapping(ordered_frames, mapping_path: Path):
    mapping = {str(i): fr for i, fr in enumerate(ordered_frames)}
    save_json(mapping, mapping_path)
    print(f"✅ Frame mapping saved → {mapping_path}")


def load_mapping(mapping_path: Path):
    raw = load_json(mapping_path)
    return {int(k): int(v) for k, v in raw.items()}


# ═══════════════════ REVERSE: remap corrected export back ══════════════════

def remap_track_xml_frames(xml_path: Path, mapping: dict, out_path: Path):
    """Rewrites every shape's 'frame' attribute inside every <track> from
    the clip's LOCAL index back to its ORIGINAL frame number, in place on
    the parsed tree (everything else — labels, attributes, ids — is
    preserved exactly as CVAT exported it)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "annotations":
        raise ValueError(f"Unexpected root tag: {root.tag}")

    max_original = max(mapping.values())
    n_remapped = 0
    n_interpolated = 0

    for track in root.findall("track"):
        for shape in list(track):
            if shape.tag not in SHAPE_TAGS:
                continue
            frame_attr = shape.get("frame")
            if frame_attr is None:
                continue
            local_idx = int(frame_attr)
            if shape.get("keyframe") == "0":
                n_interpolated += 1
            if local_idx in mapping:
                shape.set("frame", str(mapping[local_idx]))
            else:
                # A terminator one past the last local frame has no mapping
                # entry; push it safely out of range. It's outside="1", so
                # downstream tooling (export_yolo_dataset.py) ignores it anyway.
                shape.set("frame", str(max_original + 1))
            n_remapped += 1

    # Cosmetic only — not used by export_yolo_dataset.py, but keeps the file consistent.
    size_el = root.find("meta/task/size")
    if size_el is not None:
        size_el.text = str(max_original + 1)
    stop_el = root.find("meta/task/segments/segment/stop")
    if stop_el is not None:
        stop_el.text = str(max_original)

    try:
        ET.indent(root, space="  ")
    except AttributeError:
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)

    print(f"✅ Remapped {n_remapped} shape entries to original frame numbers → {out_path}")
    if n_interpolated:
        print(f"⚠️  {n_interpolated} of those were non-keyframe (interpolated) entries.")
        print("    The sampled frames aren't consecutive in time, so interpolated positions")
        print("    between them aren't temporally meaningful — double-check any objects you")
        print("    linked across frames with Track mode during CVAT review.")
    return n_remapped, n_interpolated


# ════════════════════════════ MENU / ORCHESTRATION ══════════════════════════

def run_forward():
    frame_files = list_files(FRAMES_DIR, {".txt"})
    if not frame_files:
        print(f"❌ No frame lists found in {FRAMES_DIR}. Run generate_cvat_annotations.py first.")
        return
    print("Select the frame list to build a review clip from:")
    frame_file = choose_from_list(frame_files, "Select frame list")
    video_name = frame_file.stem

    video_candidates = [v for v in list_files(VIDEOS_DIR, VIDEO_EXTS) if v.stem == video_name]
    if not video_candidates:
        print(f"❌ No video named '{video_name}.*' found in {VIDEOS_DIR}")
        return
    video_path = video_candidates[0]

    requested_frames = load_frame_list(frame_file)
    if not requested_frames:
        print(f"❌ {frame_file} is empty.")
        return

    meta = get_video_meta(video_path)
    out_of_range = [f for f in requested_frames if f >= meta["total"]]
    if out_of_range:
        print(f"❌ {len(out_of_range)} frame(s) in {frame_file.name} are beyond the video's "
              f"{meta['total']} frames (e.g. {out_of_range[:5]}). Fix the frame list and retry.")
        return

    xml_path = CVAT_DIR / f"{video_name}.xml"
    if xml_path.exists():
        image_records, img_w, img_h = parse_image_format_xml(xml_path)
        all_labels = sorted({d["label"] for dets in image_records.values() for d in dets}) or DEFAULT_LABELS
    else:
        print(f"⚠️  No pre-annotation XML found at {xml_path} — building a BLANK review clip (no boxes).")
        image_records, all_labels = {}, DEFAULT_LABELS
        img_w = img_h = None
    img_w = img_w or meta["width"]
    img_h = img_h or meta["height"]

    fps = prompt_with_default(
        "Playback FPS for the review clip (frames aren't consecutive, so this is just for comfortable scrubbing)",
        DEFAULT_CLIP_FPS, int)

    ensure_dirs()
    clip_path = CLIPS_DIR / f"{video_name}_review.mp4"
    actual_frames = build_review_clip(video_path, requested_frames, clip_path, fps=fps)

    review_xml_path = CLIPS_DIR / f"{video_name}_review.xml"
    build_track_xml(image_records, actual_frames, video_name, img_w, img_h,
                     review_xml_path, all_labels, task_name=f"{video_name}_review")

    mapping_path = CLIPS_DIR / f"{video_name}_mapping.json"
    save_mapping(actual_frames, mapping_path)

    print(f"""
══════════════════════════════════════════════
  REVIEW CLIP READY
  Clip      → {clip_path}
  CVAT XML  → {review_xml_path}
  Mapping   → {mapping_path}   (keep this — needed for the reverse step)
══════════════════════════════════════════════

Next steps
──────────
1. In CVAT: create a new task → type 'Video' → upload {clip_path.name}.
2. Actions → Upload annotations → format 'CVAT 1.1' → select {review_xml_path.name}.
3. Review/correct the boxes. For NEW objects use Shape mode, not Track —
   the sampled frames aren't consecutive in time, so an interpolated position
   between two of them isn't meaningful.
4. When done, export annotations (format 'CVAT for video 1.1'), drop that
   file into {CLIPS_DIR}, then come back here and run the reverse-mapping
   option.
""")


def run_reverse():
    mapping_files = list_files(CLIPS_DIR, {".json"})
    if not mapping_files:
        print(f"❌ No mapping files found in {CLIPS_DIR}. Run the forward step first.")
        return
    print("Select the mapping file for this video:")
    mapping_file = choose_from_list(mapping_files, "Select mapping file")
    video_name = mapping_file.stem.replace("_mapping", "")
    mapping = load_mapping(mapping_file)

    print(f"\nSelect the corrected CVAT export for '{video_name}' "
          f"(drop it into {CLIPS_DIR} if it isn't listed below):")
    # Keep the XML selection tied to the mapping selected above.  A corrected
    # CVAT export may overwrite the generated ``<video>_review.xml`` or may be
    # saved under another name beginning with ``<video>_``.
    corrected_candidates = [
        f for f in list_files(CLIPS_DIR, {".xml"})
        if (f.stem == video_name or f.stem.startswith(f"{video_name}_"))
        and not f.name.endswith("_final.xml")
    ]
    if not corrected_candidates:
        print(f"❌ No candidate .xml files found in {CLIPS_DIR}. Place the corrected export there and re-run.")
        return
    corrected_xml = choose_from_list(corrected_candidates, "Select corrected CVAT export")

    out_path = CLIPS_DIR / f"{video_name}_final.xml"
    remap_track_xml_frames(corrected_xml, mapping, out_path)

    print(f"""
══════════════════════════════════════════════
  FINAL XML READY (original frame numbers restored)
  {out_path}
══════════════════════════════════════════════

Next step
─────────
Copy {out_path.name} into export_yolo_dataset.py's xml/ folder as '{video_name}.xml'
(and make sure its frames/{video_name}.txt has the same frame list you started
with), then run export_yolo_dataset.py's full pipeline against the ORIGINAL video
to get the final original/labels/annotated set, named
'{video_name}_<original_frame_no>'.
""")


def main_menu():
    while True:
        print("\n" + "=" * 60)
        print("REVIEW-CLIP PIPELINE  (sparse frames <-> short CVAT video task)")
        print("=" * 60)
        print("  [1] Build review clip  (forward: frames.txt + XML -> short video + local XML)")
        print("  [2] Remap corrected export back to original frame numbers  (reverse)")
        print("  [0] Exit")
        choice = input("\nChoice: ").strip()

        if choice == "1":
            run_forward()
        elif choice == "2":
            run_reverse()
        elif choice == "0":
            print("Bye!")
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main_menu()
