import os
import ffmpeg


def convert_avi_to_mp4(input_file, output_file):
    """Converts an AVI video to a CVAT-compatible MP4 format using H.264/AAC."""
    if not os.path.exists(input_file):
        print(f"Error: The file '{input_file}' does not exist.")
        return

    print(f"Starting conversion: {input_file} -> {output_file}")
    print("This might take a moment depending on the video size...")

    try:
        (
            ffmpeg.input(input_file)
            .output(
                output_file,
                vcodec="libx264",  # H.264 video codec (CVAT preferred)
                acodec="aac",  # AAC audio codec
                pix_fmt="yuv420p",  # Ensures compatibility with standard web players
                crf=23,  # Constant Rate Factor (18-28 is a good quality/size balance)
            )
            # overwrite_output() prevents the script from stalling if the file exists
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        print(f"Success! Clean MP4 created at: {output_file}")

    except ffmpeg.Error as e:
        print("\nAn error occurred during video conversion:")
        # Decode and print the FFmpeg error log for troubleshooting
        print(e.stderr.decode("utf8"))


if __name__ == "__main__":
    # Replace these with your actual file names/paths
    INPUT_VIDEO = "raw_data/videos/76_RC_PTZ 1_20260427_210000_20260427_211500_4.AVI"
    OUTPUT_VIDEO = "raw_data/videos/76_RC_PTZ 1_20260427_210000_20260427_211500_4.mp4"

    convert_avi_to_mp4(INPUT_VIDEO, OUTPUT_VIDEO)