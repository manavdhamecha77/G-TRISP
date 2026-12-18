
"""
Rename annotation files from:
  frame_XXXXXX_annotated.txt
To:
  [video_name]_[frame_number].txt

Simply edit the FOLDER_PATH and VIDEO_NAME variables below, then run:
  python3 rename_label_files.py
"""

from pathlib import Path


# ============================================================================
# EDIT THESE TWO VARIABLES
# ============================================================================

# Path to your annotations folder
FOLDER_PATH = "./text"  # Change this to your folder path

# Name for your video/camera
VIDEO_NAME = "hiv00031-night-navrangpura"  # Change this to your desired name

# ============================================================================
# END OF CONFIGURATION
# ============================================================================


def rename_files(folder_path, video_name):
    """Rename all annotation files in the folder."""
    
    folder = Path(folder_path)
    
    # Check if folder exists
    if not folder.exists():
        print(f"❌ Error: Folder '{folder_path}' does not exist!")
        return False
    
    # Find all .txt files matching the pattern
    txt_files = sorted(folder.glob("frame_*_annotated.txt"))
    
    if not txt_files:
        print(f"❌ Error: No 'frame_*_annotated.txt' files found in '{folder_path}'")
        return False
    
    print(f"Found {len(txt_files)} files to rename")
    print(f"Video name: {video_name}\n")
    
    # Rename each file
    renamed_count = 0
    for old_file in txt_files:
        try:
            # Extract frame number from filename
            # filename: frame_XXXXXX_annotated.txt
            # Remove "_annotated.txt" and split by "_"
            filename_without_suffix = old_file.name.replace("_annotated.txt", "")
            frame_number = filename_without_suffix.split("_")[1]
            
            # Create new filename
            new_filename = f"{video_name}_{frame_number}.txt"
            new_file_path = old_file.parent / new_filename
            
            # Rename the file
            old_file.rename(new_file_path)
            
            print(f"✓ {old_file.name:40s} → {new_filename}")
            renamed_count += 1
            
        except Exception as e:
            print(f"❌ Error renaming {old_file.name}: {e}")
    
    print(f"\n✓ Successfully renamed {renamed_count}/{len(txt_files)} files!")
    return True


if __name__ == "__main__":
    rename_files(FOLDER_PATH, VIDEO_NAME)