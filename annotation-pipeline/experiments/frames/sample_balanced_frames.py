import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import random

XML_PATH = "annotations_1.xml"
OUTPUT_PATH = "frames.txt"

TARGET_FRAMES = 700

# Higher weight = more likely to be selected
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

tree = ET.parse(XML_PATH)
root = tree.getroot()

# frame -> classes present
frame_classes = defaultdict(set)

# stats
object_counts = Counter()
class_frames = defaultdict(set)

for track in root.findall("track"):
    label = track.get("label", "").upper()

    for box in track.findall("box"):
        if box.get("outside") != "0":
            continue

        frame = int(box.get("frame"))

        frame_classes[frame].add(label)

        object_counts[label] += 1
        class_frames[label].add(frame)

print("=" * 60)
print("FULL XML STATISTICS")
print("=" * 60)

print(f"{'Class':<20} {'Objects':>10} {'Frames':>10}")
print("-" * 42)

for label in sorted(object_counts):
    print(
        f"{label:<20}"
        f"{object_counts[label]:>10}"
        f"{len(class_frames[label]):>10}"
    )

# --------------------------------------------------
# Smart balanced sampling
# --------------------------------------------------

TARGET_FRAMES = 700
MIN_FRAME_GAP = 20   # ~2 sec at 30 FPS

# Build class -> frames mapping
frames_by_class = defaultdict(list)

for frame, classes in frame_classes.items():
    for cls in classes:
        frames_by_class[cls].append(frame)

for cls in frames_by_class:
    random.shuffle(frames_by_class[cls])

selected = set()
blocked = set()

# Priority order
priority_classes = [
    "PEDESTRIAN",
    "BUS",
    "HCV",
    "LCV",
    "THREE-WHEELER",
    "TWO-WHEELER",
    "CAR"
]

# Desired quotas
quotas = {
    "PEDESTRIAN": 150,
    "BUS": 100,
    "HCV": 120,
    "LCV": 100,
    "THREE-WHEELER": 80,
    "TWO-WHEELER": 80,
    "CAR": 70
}

for cls in priority_classes:

    count = 0

    for frame in frames_by_class.get(cls, []):

        if count >= quotas[cls]:
            break

        if frame in blocked:
            continue

        selected.add(frame)
        count += 1

        for f in range(
            frame - MIN_FRAME_GAP,
            frame + MIN_FRAME_GAP + 1
        ):
            blocked.add(f)

# Fill remaining slots from all remaining frames
remaining = list(frame_classes.keys())
random.shuffle(remaining)

for frame in remaining:

    if len(selected) >= TARGET_FRAMES:
        break

    if frame in blocked:
        continue

    selected.add(frame)

    for f in range(
        frame - MIN_FRAME_GAP,
        frame + MIN_FRAME_GAP + 1
    ):
        blocked.add(f)

selected = sorted(selected)

print(f"\nSelected {len(selected)} frames")

# --------------------------------------------------
# Save frames.txt
# --------------------------------------------------

selected.sort()

with open(OUTPUT_PATH, "w") as f:
    for frame in selected:
        f.write(f"{frame}\n")

# --------------------------------------------------
# Coverage statistics
# --------------------------------------------------

sampled_class_frames = Counter()

for frame in selected:
    for cls in frame_classes[frame]:
        sampled_class_frames[cls] += 1

print("\n")
print("=" * 60)
print("SAMPLED DATASET")
print("=" * 60)

print(f"Selected Frames: {len(selected)}")

print(f"\n{'Class':<20} {'Sampled Frames':>15}")
print("-" * 38)

for cls in sorted(sampled_class_frames):
    print(
        f"{cls:<20}"
        f"{sampled_class_frames[cls]:>15}"
    )

print("-" * 38)

print(f"\nSaved selected frames to {OUTPUT_PATH}")