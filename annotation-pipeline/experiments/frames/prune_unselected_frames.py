from pathlib import Path
import re

RESULTS_DIR = Path("result_76")
FRAMES_FILE = "frames.txt"

# --------------------------------------------------
# Load frames to keep
# --------------------------------------------------

with open(FRAMES_FILE, "r") as f:
    keep_frames = {
        int(line.strip())
        for line in f
        if line.strip()
    }

print(f"Frames to keep: {len(keep_frames)}")

# --------------------------------------------------
# Process folders
# --------------------------------------------------

folders = [
    RESULTS_DIR / "labels",
    RESULTS_DIR / "original",
    RESULTS_DIR / "annotated",
]

deleted = 0
kept = 0

for folder in folders:

    print(f"\nProcessing: {folder}")

    for file in folder.iterdir():

        if not file.is_file():
            continue

        # Matches:
        # video_0598.jpg
        # video_0598_.jpg
        # video_0598.txt
        # video_0598_.txt

        m = re.search(r'_(\d+)_?(?=\.[^.]+$)', file.name)

        if not m:
            print(f"Could not parse: {file.name}")
            continue

        frame_no = int(m.group(1))

        if frame_no in keep_frames:
            kept += 1
        else:
            file.unlink()
            deleted += 1

print("\n" + "=" * 50)
print(f"Kept files   : {kept}")
print(f"Deleted files: {deleted}")
print("=" * 50)
