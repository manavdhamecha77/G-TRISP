"""Filter a CVAT image-annotation XML using a selected-frame text file.

XML files are read from ``./results/cvat`` and frame lists from
``./results/frames``.  Each non-empty line in a frame list must be either a
frame number or a filename whose stem ends in a frame number.  The frame
number at the end of each CVAT image filename is used for matching.

The source XML is never changed.  A filtered copy named
``<xml-name>_filtered.xml`` is written beside it.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CVAT_DIR = RESULTS_DIR / "cvat"
FRAMES_DIR = RESULTS_DIR / "frames"
FRAME_AT_END = re.compile(r"(\d+)$")


def choose_file(files: list[Path], prompt: str) -> Path:
    print(prompt)
    for index, file in enumerate(files, 1):
        print(f"  [{index}] {file.name}")

    while True:
        answer = input("Selection (number): ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(files):
            return files[int(answer) - 1]
        print("Invalid selection. Try again.")


def frame_number(value: str) -> int | None:
    """Return the trailing frame number from an integer or filename."""
    value = value.strip()
    if not value:
        return None

    # Path.stem also makes lists containing full image filenames convenient.
    candidate = Path(value).stem if Path(value).suffix else value
    match = FRAME_AT_END.search(candidate)
    return int(match.group(1)) if match else None


def read_selected_frames(frame_file: Path) -> set[int]:
    selected: set[int] = set()
    invalid_lines: list[int] = []

    with frame_file.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            number = frame_number(line)
            if number is None:
                invalid_lines.append(line_number)
            else:
                selected.add(number)

    if invalid_lines:
        sample = ", ".join(map(str, invalid_lines[:10]))
        extra = "..." if len(invalid_lines) > 10 else ""
        raise ValueError(f"Invalid frame value on line(s): {sample}{extra}")
    if not selected:
        raise ValueError("The selected-frame file contains no frame numbers.")
    return selected


def parse_xml(xml_file: Path) -> ET.ElementTree:
    try:
        return ET.parse(xml_file)
    except ET.ParseError as error:
        raise ValueError(f"Invalid XML: {error}") from error


def filter_images(
    tree: ET.ElementTree, selected: set[int]
) -> tuple[int, int, set[int]]:
    """Remove unselected images and return kept, original, and missing data."""
    root = tree.getroot()
    images = root.findall("image")
    if not images:
        raise ValueError("No top-level <image> elements were found in the XML.")

    frame_to_images: dict[int, list[ET.Element]] = {}
    unnamed: list[str] = []
    for image in images:
        name = image.get("name", "")
        number = frame_number(name)
        if number is None:
            unnamed.append(name or "<missing name>")
        else:
            frame_to_images.setdefault(number, []).append(image)

    if unnamed:
        sample = ", ".join(unnamed[:5])
        raise ValueError(
            "Could not read a trailing frame number from image name(s): " + sample
        )

    duplicate_frames = {
        number for number, matching_images in frame_to_images.items()
        if len(matching_images) > 1
    }
    if duplicate_frames:
        sample = ", ".join(map(str, sorted(duplicate_frames)[:10]))
        raise ValueError(f"Duplicate frame number(s) in XML image names: {sample}")

    kept_images = [
        image
        for image in images
        if frame_number(image.get("name", "")) in selected
    ]
    missing = selected - frame_to_images.keys()
    if not kept_images:
        raise ValueError("None of the selected frame numbers occur in the XML.")

    for image in images:
        root.remove(image)
    for new_id, image in enumerate(kept_images):
        image.set("id", str(new_id))
        root.append(image)

    update_metadata(root, len(kept_images))
    return len(kept_images), len(images), missing


def update_metadata(root: ET.Element, image_count: int) -> None:
    size = root.find("./meta/task/size")
    if size is not None:
        size.text = str(image_count)

    segments = root.findall("./meta/task/segments/segment")
    if len(segments) == 1:
        start = segments[0].find("start")
        stop = segments[0].find("stop")
        if start is not None:
            start.text = "0"
        if stop is not None:
            stop.text = str(image_count - 1)


def matching_frame_file(xml_file: Path, frame_files: list[Path]) -> Path | None:
    matches = [file for file in frame_files if file.stem == xml_file.stem]
    return matches[0] if len(matches) == 1 else None


def main() -> None:
    if not CVAT_DIR.is_dir():
        print(f"ERROR: CVAT directory not found: {CVAT_DIR}")
        return
    if not FRAMES_DIR.is_dir():
        print(f"ERROR: Frames directory not found: {FRAMES_DIR}")
        return

    xml_files = sorted(
        (file for file in CVAT_DIR.glob("*.xml") if not file.stem.endswith("_filtered")),
        key=lambda file: file.name.lower(),
    )
    frame_files = sorted(FRAMES_DIR.glob("*.txt"), key=lambda file: file.name.lower())
    if not xml_files:
        print(f"ERROR: No source XML files found in {CVAT_DIR}")
        return
    if not frame_files:
        print(f"ERROR: No frame-list TXT files found in {FRAMES_DIR}")
        return

    xml_file = choose_file(xml_files, "Select the CVAT XML to filter:")
    frame_file = matching_frame_file(xml_file, frame_files)
    if frame_file is None:
        frame_file = choose_file(frame_files, "Select the frame list to use:")
    else:
        print(f"Frame list: {frame_file.name} (matched by name)")

    try:
        selected = read_selected_frames(frame_file)
        tree = parse_xml(xml_file)
        kept, original, missing = filter_images(tree, selected)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        return

    output_file = xml_file.with_name(f"{xml_file.stem}_filtered.xml")
    print(f"\nSource XML:     {xml_file.name}")
    print(f"Selected list:  {frame_file.name} ({len(selected)} unique frames)")
    print(f"Images retained: {kept} of {original}")
    if missing:
        sample = ", ".join(map(str, sorted(missing)[:10]))
        extra = "..." if len(missing) > 10 else ""
        print(f"WARNING: {len(missing)} selected frame(s) were absent: {sample}{extra}")
    print(f"Output XML:     {output_file.name}")

    if output_file.exists():
        print("WARNING: The output file already exists and will be replaced.")
    if input("Continue? [y/N]: ").strip().lower() not in {"y", "yes"}:
        print("Cancelled.")
        return

    try:
        ET.indent(tree, space="  ")
        tree.write(output_file, encoding="utf-8", xml_declaration=True)
    except OSError as error:
        print(f"ERROR: Could not write filtered XML: {error}")
        return

    print(f"Done. Wrote {kept} annotated images to {output_file}.")


if __name__ == "__main__":
    main()
