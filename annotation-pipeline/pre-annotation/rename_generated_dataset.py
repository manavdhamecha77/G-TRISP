"""Rename one generated video dataset inside ./output.

The selected dataset folder and matching files in its original, annotated,
and labels subfolders are renamed from the old video-name prefix to the new
one.  File extensions and frame-number suffixes are preserved.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
DATA_SUBFOLDERS = {"original", "annotated", "labels"}
INVALID_NAME_CHARS = set('<>:"/\\|?*')


def choose_dataset(folders: list[Path]) -> Path:
    print("Select the video folder to rename:")
    for index, folder in enumerate(folders, 1):
        print(f"  [{index}] {folder.name}")

    while True:
        answer = input("Selection (number): ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(folders):
            return folders[int(answer) - 1]
        print("Invalid selection. Try again.")


def valid_new_name(name: str) -> bool:
    return (
        bool(name)
        and name not in {".", ".."}
        and not any(char in INVALID_NAME_CHARS for char in name)
        and not name.endswith((" ", "."))
    )


def build_rename_plan(dataset: Path, new_name: str) -> list[tuple[Path, Path]]:
    old_name = dataset.name
    old_prefix = f"{old_name}_"
    plan = []

    subfolders = [
        folder
        for folder in dataset.iterdir()
        if folder.is_dir() and folder.name.lower() in DATA_SUBFOLDERS
    ]

    missing = DATA_SUBFOLDERS - {folder.name.lower() for folder in subfolders}
    if missing:
        raise RuntimeError(
            "Missing required subfolder(s): " + ", ".join(sorted(missing))
        )

    for folder in subfolders:
        for source in folder.rglob("*"):
            if not source.is_file():
                continue
            if source.name.startswith(old_prefix):
                destination = source.with_name(
                    new_name + source.name[len(old_name):]
                )
                plan.append((source, destination))

    return plan


def check_collisions(plan: list[tuple[Path, Path]], new_dataset: Path) -> None:
    if new_dataset.exists():
        raise RuntimeError(f"Destination folder already exists: {new_dataset.name}")

    destinations = [destination for _, destination in plan]
    duplicates = {path for path in destinations if destinations.count(path) > 1}
    collisions = duplicates | {path for path in destinations if path.exists()}
    if collisions:
        sample = "\n  ".join(str(path) for path in sorted(collisions)[:10])
        raise RuntimeError(f"Destination file collision(s):\n  {sample}")


def perform_rename(
    dataset: Path, new_dataset: Path, plan: list[tuple[Path, Path]]
) -> None:
    completed = []
    try:
        for source, destination in plan:
            source.rename(destination)
            completed.append((source, destination))
        dataset.rename(new_dataset)
    except Exception:
        for source, destination in reversed(completed):
            if destination.exists() and not source.exists():
                destination.rename(source)
        raise


def main() -> None:
    if not OUTPUT_DIR.is_dir():
        print(f"ERROR: Output directory not found: {OUTPUT_DIR}")
        return

    datasets = sorted(
        (folder for folder in OUTPUT_DIR.iterdir() if folder.is_dir()),
        key=lambda folder: folder.name.lower(),
    )
    if not datasets:
        print(f"ERROR: No video folders found in {OUTPUT_DIR}")
        return

    dataset = choose_dataset(datasets)
    old_name = dataset.name

    while True:
        new_name = input(f"New name for '{old_name}': ").strip()
        if valid_new_name(new_name):
            break
        print("Invalid folder name. Do not use Windows-invalid characters.")

    if new_name == old_name:
        print("Nothing to rename: the new name is unchanged.")
        return

    new_dataset = dataset.with_name(new_name)
    try:
        plan = build_rename_plan(dataset, new_name)
        check_collisions(plan, new_dataset)
    except (OSError, RuntimeError) as error:
        print(f"ERROR: {error}")
        return

    print(f"\nFolder: {old_name} -> {new_name}")
    print(f"Files to rename: {len(plan)}")
    if input("Continue? [y/N]: ").strip().lower() not in {"y", "yes"}:
        print("Cancelled.")
        return

    try:
        perform_rename(dataset, new_dataset, plan)
    except OSError as error:
        print(f"ERROR: Rename failed and file changes were rolled back: {error}")
        return

    print(f"Done. Renamed folder and {len(plan)} files.")


if __name__ == "__main__":
    main()
