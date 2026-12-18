import os
import cv2


def get_video_info(video_path):
    # Check if the file exists
    if not os.path.isfile(video_path):
        return f"Error: File '{video_path}' not found."

    # Open the video file
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return "Error: Could not open the video file."

    # Retrieve frame rate (FPS) and total number of frames
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    # Calculate total duration in seconds
    duration = total_frames / fps if fps > 0 else 0

    # Release the video capture object
    cap.release()

    return {"fps": round(fps, 3), "duration_seconds": round(duration, 2)}


# Example usage:
if __name__ == "__main__":
    # Replace with your actual MP4 file path
    video_file = "videos/commerce_six_cam_3_hiv00194.mp4"

    info = get_video_info(video_file)

    if isinstance(info, dict):
        print(f"Frame Rate (FPS): {info['fps']}")
        print(f"Total Duration: {info['duration_seconds']} seconds")
        print(f"Total Duration: {info['duration_seconds']/60} minutes")
        print(f"Total Duration: {info['duration_seconds']/3600} hours")
    else:
        print(info)
