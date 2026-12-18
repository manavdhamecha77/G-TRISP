import cv2
import xml.etree.ElementTree as ET
import os

def hex_to_bgr(hex_str):
    hex_str = hex_str.lstrip('#')
    r = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    b = int(hex_str[4:6], 16)
    return (b, g, r)

def annotate_video(video_path, xml_path, output_path, trace_sec=2, start_frame=0, end_frame=None):
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        return
    if not os.path.exists(xml_path):
        print(f"XML not found: {xml_path}")
        return

    # Color Mapping from provided JSON
    LABEL_COLORS = {
        "Car": hex_to_bgr("#ffa500"),
        "HCV": hex_to_bgr("#ff0000"),
        "Three-wheeler": hex_to_bgr("#ffff00"),
        "Two-wheeler": hex_to_bgr("#800080"),
        "Bus": hex_to_bgr("#0000ff"),
        "LCV": hex_to_bgr("#00ff00"),
        "Pedestrian": hex_to_bgr("#ffc0cb")
    }
    DEFAULT_COLOR = (0, 255, 0)

    # Parse XML
    print("Parsing XML...")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    tracks = {}
    for track in root.findall('track'):
        track_id = int(track.get('id'))
        label = track.get('label')
        boxes = {}
        for box in track.findall('box'):
            if box.get('outside') == '1':
                continue
            frame = int(box.get('frame'))
            xtl = float(box.get('xtl'))
            ytl = float(box.get('ytl'))
            xbr = float(box.get('xbr'))
            ybr = float(box.get('ybr'))
            boxes[frame] = (int(xtl), int(ytl), int(xbr), int(ybr))
        
        if boxes:
            tracks[track_id] = {'label': label, 'boxes': boxes}

    # Open Video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0 or fps is None:
        fps = 25.0 # Assuming 25 if unknown

    if end_frame is None or end_frame > total_frames:
        end_frame = total_frames
    
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"Processing video: {width}x{height} @ {fps} FPS, Frames {start_frame} to {end_frame}")
    
    frame_idx = start_frame
    while cap.isOpened() and frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        # Draw current boxes (no tracking traces)
        for track_id, data in tracks.items():
            if frame_idx in data['boxes']:
                bbox = data['boxes'][frame_idx]
                xtl, ytl, xbr, ybr = bbox
                color = LABEL_COLORS.get(data['label'], DEFAULT_COLOR)
                
                # Draw Box
                cv2.rectangle(frame, (xtl, ytl), (xbr, ybr), color, 2)
                cv2.putText(frame, f"{data['label']} {track_id}", (xtl, ytl - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                

        out.write(frame)
        frame_idx += 1
        
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{end_frame} frames", end='\r', flush=True)

    cap.release()
    out.release()
    print(f"\nFinished! Annotated video saved to {output_path}")

if __name__ == "__main__":
    video_file = "data/76_RC_PTZ 1_20260427_210000_20260427_211500_4.mp4"
    xml_file = "annotations_1.xml"
    output_file = "76_RC_PTZ 1_20260427_210000_20260427_211500_4_annotated.mp4"
    
    # Set your custom range here
    START_FRAME = 0
    END_FRAME = 100 # Set to None for full video
    
    annotate_video(video_file, xml_file, output_file, start_frame=START_FRAME, end_frame=END_FRAME)