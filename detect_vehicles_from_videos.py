import os
import cv2
import math
from ultralytics import YOLO

# Paths
VIDS_DIR = 'vids'
MODEL_PATH = 'runs/train/yolov8_custom/weights/best.pt'
SPLITS = {'train': 0.7, 'valid': 0.2, 'test': 0.1}
BASE_DIR = 'dataset'

# Create directory structure
SUBDIRS = {}
for split in ['train', 'valid', 'test']:
    SUBDIRS[split] = {
        'images': os.path.join(BASE_DIR, split, 'images'),
        'labels': os.path.join(BASE_DIR, split, 'labels')
    }
    os.makedirs(SUBDIRS[split]['images'], exist_ok=True)
    os.makedirs(SUBDIRS[split]['labels'], exist_ok=True)

# Load YOLOv8 model
model = YOLO(MODEL_PATH)

# Helper to save YOLO label - FIXED VERSION
def save_yolo_label(label_path, detections, img_w, img_h):
    """
    Save detections in YOLO format: class x_center y_center width height
    All values normalized to [0, 1]
    """
    with open(label_path, 'w') as f:
        for det in detections:
            cls, x, y, w, h = det
            # Normalize coordinates
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h
            # Write in YOLO format
            f.write(f"{cls} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

# Process videos
video_files = [f for f in os.listdir(VIDS_DIR) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
total_videos = len(video_files)

for vid_num, video_file in enumerate(video_files, start=1):
    print(f"Processing video {vid_num}/{total_videos}: {video_file}")
    video_path = os.path.join(VIDS_DIR, video_file)
    cap = cv2.VideoCapture(video_path)
    
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25  # fallback if FPS not detected
    frame_interval = int(fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate split boundaries for this video
    split_points = [
        0,
        math.floor(SPLITS['train'] * total_frames),
        math.floor((SPLITS['train'] + SPLITS['valid']) * total_frames),
        total_frames
    ]
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_interval == 0:
            # Determine split for this frame
            if frame_idx < split_points[1]:
                split = 'train'
            elif frame_idx < split_points[2]:
                split = 'valid'
            else:
                split = 'test'
            
            img_h, img_w = frame.shape[:2]
            results = model(frame)
            
            detection_idx = 0
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = frame[y1:y2, x1:x2]
                    
                    # Use unique name: video, frame, detection index, class
                    img_name = f"{os.path.splitext(video_file)[0]}_frame{frame_idx}_det{detection_idx}_cls{cls}.jpg"
                    label_name = img_name.replace('.jpg', '.txt')
                    
                    img_path = os.path.join(SUBDIRS[split]['images'], img_name)
                    label_path = os.path.join(SUBDIRS[split]['labels'], label_name)
                    
                    # Save cropped image
                    cv2.imwrite(img_path, crop)
                    
                    # For cropped images, the entire crop is the object
                    # So the bounding box fills the entire image (starts at 0,0)
                    crop_h, crop_w = crop.shape[:2]
                    save_yolo_label(label_path, [(cls, 0, 0, crop_w, crop_h)], crop_w, crop_h)
                    
                    detection_idx += 1
        
        frame_idx += 1
    
    cap.release()

print('Detection and saving complete.')