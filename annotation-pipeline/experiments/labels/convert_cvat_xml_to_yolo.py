#!/usr/bin/env python3
"""
Convert CVAT XML (large dataset: 18,007 frames) to per-frame YOLO-style .txt files.

Output format per line:
  class_id  cx  cy  w  h
where cx, cy, w, h are normalised to [0, 1] by the image width/height.

Class mapping:
  0: CAR
  1: BUS
  2: HCV
  3: LCV
  4: TWO-WHEELER
  5: THREE-WHEELER
  6: PEDESTRIAN
"""

import xml.etree.ElementTree as ET
import os
import sys
from collections import defaultdict

# ── class map (case-insensitive) ─────────────────────────────────────────
LABEL_MAP = {
    "car":           0,
    "bus":           1,
    "hcv":           2,
    "lcv":           3,
    "two-wheeler":   4,
    "three-wheeler": 5,
    "pedestrian":    6,
}

def pixel_to_yolo(xtl, ytl, xbr, ybr, img_w, img_h):
    """Convert pixel bounding box to normalised cx, cy, w, h."""
    cx = (xtl + xbr) / 2.0 / img_w
    cy = (ytl + ybr) / 2.0 / img_h
    w  = (xbr - xtl) / img_w
    h  = (ybr - ytl) / img_h
    return cx, cy, w, h


def convert(xml_path: str, output_dir: str):
    print(f"Parsing XML: {xml_path}")
    print("This may take a moment for large datasets...\n")
    
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # ── image dimensions from <original_size> ───────────────────────────────
    meta = root.find("meta")
    orig = meta.find("original_size") if meta is not None else None
    if orig is not None:
        img_w = float(orig.find("width").text)
        img_h = float(orig.find("height").text)
    else:
        img_w, img_h = 1920.0, 1080.0
        print(f"⚠️  Warning: <original_size> not found, using {img_w}x{img_h}\n")

    print(f"Image dimensions: {int(img_w)} x {int(img_h)}")

    # ── collect annotations per frame ───────────────────────────────────────
    frame_data = defaultdict(list)
    
    skipped_labels  = set()
    skipped_outside = 0
    total_boxes     = 0
    total_tracks    = 0

    # Parse all tracks
    print("Reading tracks and boxes...")
    all_tracks = list(root.iter("track"))
    total_track_count = len(all_tracks)
    
    for track_idx, track in enumerate(all_tracks):
        total_tracks += 1
        if (track_idx + 1) % 500 == 0:
            print(f"  Processed {track_idx + 1}/{total_track_count} tracks...")
        
        label = track.attrib.get("label", "").strip().lower()
        class_id = LABEL_MAP.get(label)

        if class_id is None:
            skipped_labels.add(track.attrib.get("label", "?"))
            continue

        for box in track.iter("box"):
            # skip interpolated "outside" boxes
            if box.attrib.get("outside", "0") == "1":
                skipped_outside += 1
                continue

            frame  = int(box.attrib["frame"])
            xtl    = float(box.attrib["xtl"])
            ytl    = float(box.attrib["ytl"])
            xbr    = float(box.attrib["xbr"])
            ybr    = float(box.attrib["ybr"])

            cx, cy, w, h = pixel_to_yolo(xtl, ytl, xbr, ybr, img_w, img_h)
            frame_data[frame].append(
                f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            )
            total_boxes += 1

    print(f"✓ Parsed {total_tracks} tracks, {total_boxes} boxes")

    # ── write one .txt per frame ─────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)

    print("\nWriting output files...")
    sorted_frames = sorted(frame_data.keys())
    for write_idx, frame_num in enumerate(sorted_frames):
        if (write_idx + 1) % 500 == 0:
            print(f"  Written {write_idx + 1}/{len(sorted_frames)} frames...")
        
        filename = f"frame_{frame_num:06d}_annotated.txt"
        filepath = os.path.join(output_dir, filename)
        with open(filepath, "w") as f:
            f.write("\n".join(frame_data[frame_num]) + "\n")

    # ── summary ──────────────────────────────────────────────────────────────
    print(f"\n" + "="*60)
    print("CONVERSION SUMMARY")
    print("="*60)
    print(f"Total boxes written    : {total_boxes}")
    print(f"Frames with annotations: {len(frame_data)}")
    print(f"Outside boxes skipped   : {skipped_outside}")
    if skipped_labels:
        print(f"Unknown labels skipped  : {skipped_labels}")
    print(f"Output directory       : {os.path.abspath(output_dir)}")
    print("="*60 + "\n")


if __name__ == "__main__":
    xml_path   = sys.argv[1] if len(sys.argv) > 1 else "annotations_1.xml"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "annotations_yolo_AGTR"

    convert(xml_path, output_dir)
    print("✓ Done!")