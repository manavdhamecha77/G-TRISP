import xml.etree.ElementTree as ET
from pathlib import Path

ANNOTATIONS_PATH = r'annotations_1.xml'
FRAME_LIST_PATH = r'frames.txt'
OUTPUT_PATH = r'annotations_1_filtered.xml'


def filter_annotations():
    # Load target frames
    with open(FRAME_LIST_PATH, 'r') as f:
        target_frames = set(int(line.strip()) for line in f if line.strip())
    print(f"Target frames: {len(target_frames)} frames from {FRAME_LIST_PATH}")

    # Parse XML
    tree = ET.parse(ANNOTATIONS_PATH)
    root = tree.getroot()

    total_boxes_before = 0
    total_boxes_after = 0
    tracks_removed = 0

    for track in root.findall('track'):
        boxes = track.findall('box')
        total_boxes_before += len(boxes)

        # Remove boxes not in target frames
        for box in boxes:
            if int(box.get('frame')) not in target_frames:
                track.remove(box)

        kept = track.findall('box')
        total_boxes_after += len(kept)

        # Remove empty tracks entirely
        if not kept:
            root.remove(track)
            tracks_removed += 1

    # Pretty-print output
    ET.indent(tree, space='  ')
    tree.write(OUTPUT_PATH, encoding='unicode', xml_declaration=True)

    print(f"Boxes  : {total_boxes_before} → {total_boxes_after}")
    print(f"Tracks removed (no boxes left): {tracks_removed}")
    print(f"Saved  : {OUTPUT_PATH}")


if __name__ == "__main__":
    filter_annotations()
    
    