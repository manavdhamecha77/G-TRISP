"""
SOLUTION: HEVC B-frame seeking corruption fix.

The problem: Your video uses HEVC (H.265) with B-frames.
When OpenCV seeks to a frame directly (cap.set POS_FRAMES),
it can't reconstruct B-frames without their reference frames,
resulting in grey/corrupted output.

Fix options (choose ONE):
  Option A (Recommended): Re-encode to MJPEG or lossless — every frame is a keyframe.
  Option B: Sequential decode — never seek, read every frame in order (slow but safe).
  Option C: Use ffmpeg directly for frame extraction (fastest and most accurate).
"""

import subprocess
import cv2
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Paths
VIDEO_PATH = r'data/76_RC_PTZ 1_20260427_210000_20260427_211500_4.mp4'
ANNOTATIONS_PATH = r'annotations_1.xml'
FRAME_LIST_PATH = r'frames.txt'
RESULT_DIR = Path('result_76')
ORIG_DIR = RESULT_DIR / 'original'
ANNOT_DIR = RESULT_DIR / 'annotated'
TRANSCODED_PATH = r'data/76_RC_PTZ 1_20260427_210000_20260427_211500_4_keyframes.mp4'


def create_dirs():
    ORIG_DIR.mkdir(parents=True, exist_ok=True)
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)


def parse_annotations(xml_path):
    print(f"Parsing annotations from {xml_path}...")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = {}
    for track in root.findall('track'):
        label = track.get('label')
        for box in track.findall('box'):
            if box.get('outside') == '1':
                continue
            frame = int(box.get('frame'))
            xtl = float(box.get('xtl'))
            ytl = float(box.get('ytl'))
            xbr = float(box.get('xbr'))
            ybr = float(box.get('ybr'))
            if frame not in annotations:
                annotations[frame] = []
            annotations[frame].append((label, xtl, ytl, xbr, ybr))
    return annotations


def draw_annotations(frame, frame_num, annotations):
    annotated = frame.copy()
    if frame_num not in annotations:
        return annotated

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    for label, xtl, ytl, xbr, ybr in annotations[frame_num]:
        x1, y1, x2, y2 = int(xtl), int(ytl), int(xbr), int(ybr)
        color = (0, 255, 0)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4), font, font_scale, (0, 0, 0), font_thickness)

    return annotated


# ─────────────────────────────────────────────────────────────
# OPTION A (RECOMMENDED): Transcode → extract
# Re-encode to intra-only video (every frame = keyframe).
# All seeks will be accurate and corruption-free.
# ─────────────────────────────────────────────────────────────
def option_a_transcode_then_extract():
    print("=" * 60)
    print("OPTION A: Transcode to keyframe-only, then extract")
    print("=" * 60)

    # Step 1: Re-encode with ffmpeg (intra-only H.264 = all keyframes)
    if not Path(TRANSCODED_PATH).exists():
        print(f"\nStep 1: Transcoding {VIDEO_PATH} → {TRANSCODED_PATH}")
        print("This may take a few minutes...")
        cmd = [
            'ffmpeg', '-y',
            '-i', VIDEO_PATH,
            '-c:v', 'libx264',
            '-x264-params', 'keyint=1:scenecut=0',  # Force every frame = keyframe
            '-crf', '0',                              # Lossless quality
            '-an',                                    # No audio needed
            TRANSCODED_PATH
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error:\n{result.stderr}")
            print("\nTrying MJPEG fallback...")
            # Fallback: MJPEG (each frame is a JPEG — 100% seeking-safe)
            cmd_mjpeg = [
                'ffmpeg', '-y',
                '-i', VIDEO_PATH,
                '-c:v', 'mjpeg',
                '-q:v', '1',   # Best quality
                '-an',
                TRANSCODED_PATH.replace('.mp4', '.avi')
            ]
            subprocess.run(cmd_mjpeg)
            transcoded = TRANSCODED_PATH.replace('.mp4', '.avi')
        else:
            transcoded = TRANSCODED_PATH
            print("✅ Transcoding complete!")
    else:
        transcoded = TRANSCODED_PATH
        print(f"✅ Using existing transcoded video: {transcoded}")

    # Step 2: Extract frames from the clean video
    print(f"\nStep 2: Extracting frames from {transcoded}")
    _extract_frames(transcoded)


# ─────────────────────────────────────────────────────────────
# OPTION B: Sequential decode (no seeking, no corruption)
# Reads every frame in order. Slower but works on ANY codec.
# ─────────────────────────────────────────────────────────────
def option_b_sequential_decode():
    print("=" * 60)
    print("OPTION B: Sequential decode (safe, slower)")
    print("=" * 60)

    create_dirs()
    video_name = Path(VIDEO_PATH).stem

    with open(FRAME_LIST_PATH, 'r') as f:
        target_frames = sorted([int(line.strip()) for line in f if line.strip()])

    annotations = parse_annotations(ANNOTATIONS_PATH)
    target_set = set(target_frames)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_needed = target_frames[-1]
    saved = 0

    print(f"Reading sequentially up to frame {last_needed}...")
    print("(Press Ctrl+C to cancel)")

    frame_num = 0
    while frame_num <= last_needed:
        ret, frame = cap.read()
        if not ret:
            print(f"Video ended at frame {frame_num}")
            break

        if frame_num in target_set:
            filename = f"{video_name}_{frame_num:06d}.jpg"
            cv2.imwrite(str(ORIG_DIR / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            annotated = draw_annotations(frame, frame_num, annotations)
            cv2.imwrite(str(ANNOT_DIR / filename), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

            saved += 1
            print(f"  ✅ [{saved}/{len(target_frames)}] Frame {frame_num} saved", flush=True)

        frame_num += 1

    cap.release()
    print(f"\n✅ Done! {saved} frames saved.")


# ─────────────────────────────────────────────────────────────
# OPTION C: ffmpeg direct extraction (fastest, most accurate)
# Uses ffmpeg to pull exact frames — bypasses OpenCV entirely.
# ─────────────────────────────────────────────────────────────
def option_c_ffmpeg_extract():
    print("=" * 60)
    print("OPTION C: ffmpeg direct frame extraction")
    print("=" * 60)

    create_dirs()
    video_name = Path(VIDEO_PATH).stem

    with open(FRAME_LIST_PATH, 'r') as f:
        target_frames = sorted([int(line.strip()) for line in f if line.strip()])

    annotations = parse_annotations(ANNOTATIONS_PATH)

    # Get FPS first
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"FPS: {fps}")

    saved = 0
    for idx, frame_num in enumerate(target_frames):
        timestamp = frame_num / fps  # Convert frame number → timestamp in seconds
        filename = f"{video_name}_{frame_num:06d}.jpg"
        orig_path = str(ORIG_DIR / filename)

        # Use ffmpeg to extract exact frame at timestamp
        cmd = [
            'ffmpeg', '-y',
            '-ss', str(timestamp),          # Seek to timestamp
            '-i', VIDEO_PATH,
            '-frames:v', '1',               # Extract exactly 1 frame
            '-q:v', '1',                    # Best JPEG quality
            '-vf', 'scale=iw:ih',           # Keep original resolution
            orig_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0 or not Path(orig_path).exists():
            print(f"  ❌ Frame {frame_num} failed: {result.stderr[-200:]}")
            continue

        # Read extracted frame back for annotation
        frame = cv2.imread(orig_path)
        if frame is None:
            print(f"  ❌ Could not read extracted frame {frame_num}")
            continue

        annotated = draw_annotations(frame, frame_num, annotations)
        cv2.imwrite(str(ANNOT_DIR / filename), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

        saved += 1
        print(f"  ✅ [{saved}/{len(target_frames)}] Frame {frame_num} (t={timestamp:.3f}s) saved")

    print(f"\n✅ Done! {saved} frames saved.")


def _extract_frames(video_path):
    """Extract target frames from a (transcoded) video — safe to seek."""
    create_dirs()
    video_name = Path(VIDEO_PATH).stem  # Keep original name for filenames

    with open(FRAME_LIST_PATH, 'r') as f:
        target_frames = sorted([int(line.strip()) for line in f if line.strip()])

    annotations = parse_annotations(ANNOTATIONS_PATH)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {video_path}")
        return

    saved = 0
    for idx, frame_num in enumerate(target_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()

        if not ret:
            print(f"  ❌ Frame {frame_num}: failed to read")
            continue

        actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if actual != frame_num:
            print(f"  ⚠️  Frame mismatch: wanted {frame_num}, got {actual}")

        filename = f"{video_name}_{frame_num:06d}.jpg"
        cv2.imwrite(str(ORIG_DIR / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        annotated = draw_annotations(frame, frame_num, annotations)
        cv2.imwrite(str(ANNOT_DIR / filename), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

        saved += 1
        print(f"  ✅ [{saved}/{len(target_frames)}] Frame {frame_num} saved")

    cap.release()
    print(f"\n✅ Done! {saved} frames saved.")


if __name__ == "__main__":
    print("Choose extraction method:")
    print("  A = Transcode to keyframe-only video (best quality, accurate seeking)")
    print("  B = Sequential decode (safe on all codecs, slower)")
    print("  C = ffmpeg direct extract (fast, accurate)")
    choice = input("\nEnter A, B, or C [default B]: ").strip().upper() or "B"

    if choice == 'A':
        option_a_transcode_then_extract()
    elif choice == 'C':
        option_c_ffmpeg_extract()
    else:
        option_b_sequential_decode()