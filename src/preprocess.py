import cv2
import os
from pathlib import Path
from tqdm import tqdm

def extract_frames(video_path, output_dir, frame_count=30):
    """Extract evenly spaced frames from video"""
    cap = cv2.VideoCapture(video_path)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    
    frame_indices = list(range(0, total_frames, int(total_frames/frame_count)))[:frame_count]
    
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, frame_idx in tqdm(frame_indices, desc="Extracting frames"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (224, 224))
            cv2.imwrite(f"{output_dir}/frame_{idx}.jpg", frame)
    
    cap.release()

if __name__ == "__main__":
    video_file = "data/raw/faceforensics/sample_video.mp4"
    extract_frames(video_file, "data/processed/sample_frames")
