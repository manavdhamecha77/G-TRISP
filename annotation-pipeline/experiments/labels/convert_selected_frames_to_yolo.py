import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

XML_PATH = "annotations_1.xml"
FRAMES_PATH = "frames.txt"

OUTPUT_DIR = "labels"

VIDEO_PREFIX = "76_RC_PTZ 1_20260427_210000_20260427_211500_4_000017"

LABEL_MAP = {
    "car": 0,
    "bus": 1,
    "hcv": 2,
    "lcv": 3,
    "two-wheeler": 4,
    "three-wheeler": 5,
    "pedestrian": 6,
}

IMG_W = 1920
IMG_H = 1080

Path(OUTPUT_DIR).mkdir(exist_ok=True)

# --------------------------------------------------
# Read selected frames
# --------------------------------------------------

with open(FRAMES_PATH) as f:
    selected_frames = {int(line.strip()) for line in f if line.strip()}

print(f"Selected frames: {len(selected_frames)}")

# --------------------------------------------------
# Parse XML
# --------------------------------------------------

tree = ET.parse(XML_PATH)
root = tree.getroot()

frame_labels = defaultdict(list)

for track in root.findall("track"):

    label_name = track.get("label", "").lower()

    if label_name not in LABEL_MAP:
        continue

    class_id = LABEL_MAP[label_name]

    for box in track.findall("box"):

        if box.get("outside") == "1":
            continue

        frame = int(box.get("frame"))

        if frame not in selected_frames:
            continue

        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))

        cx = ((xtl + xbr) / 2) / IMG_W
        cy = ((ytl + ybr) / 2) / IMG_H
        w = (xbr - xtl) / IMG_W
        h = (ybr - ytl) / IMG_H

        frame_labels[frame].append(
            f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        )

# --------------------------------------------------
# Write YOLO labels
# --------------------------------------------------

for frame in selected_frames:

    filename = f"{VIDEO_PREFIX}_{frame:04d}.txt"

    with open(Path(OUTPUT_DIR) / filename, "w") as f:
        if frame in frame_labels:
            f.write("\n".join(frame_labels[frame]))

print(f"Created {len(selected_frames)} label files")
print(f"Frames with annotations: {len(frame_labels)}")
print(f"Saved to: {OUTPUT_DIR}")