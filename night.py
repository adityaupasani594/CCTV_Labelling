import os
import cv2
import math
import sys
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = 'runs/train/yolov8_custom/weights/best.pt'
SPLITS = {'train': 0.7, 'valid': 0.2, 'test': 0.1}
BASE_DIR = 'dataset'

# --- INPUT ---
video_path = 'vids/night.mp4'
video_file = os.path.basename(video_path)

# --- CREATE DIR STRUCTURE ---
SUBDIRS = {}
for split in ['train', 'valid', 'test']:
    SUBDIRS[split] = {
        'images': os.path.join(BASE_DIR, split, 'images'),
        'labels': os.path.join(BASE_DIR, split, 'labels')
    }
    os.makedirs(SUBDIRS[split]['images'], exist_ok=True)
    os.makedirs(SUBDIRS[split]['labels'], exist_ok=True)

# --- LOAD MODEL ---
model = YOLO(MODEL_PATH)

def save_yolo_label(label_path, detections, img_w, img_h):
    with open(label_path, 'w') as f:
        for det in detections:
            cls, x, y, w, h = det
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h
            f.write(f"{cls} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

# --- PROCESS VIDEO ---
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Failed to open video: {video_path}")
    sys.exit(1)

frame_idx = 0
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 25  # fallback
frame_interval = int(fps)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

split_points = [
    0,
    math.floor(SPLITS['train'] * total_frames),
    math.floor((SPLITS['train'] + SPLITS['valid']) * total_frames),
    total_frames
]

print(f"Processing video: {video_file} ({total_frames} frames, {fps:.2f} fps)")


processed = 0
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
        results = model(frame, verbose=False)

        detection_idx = 0
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[y1:y2, x1:x2]

                img_name = f"{os.path.splitext(video_file)[0]}_frame{frame_idx}_det{detection_idx}_cls{cls}.jpg"
                label_name = img_name.replace('.jpg', '.txt')

                img_path = os.path.join(SUBDIRS[split]['images'], img_name)
                label_path = os.path.join(SUBDIRS[split]['labels'], label_name)

                cv2.imwrite(img_path, crop)
                crop_h, crop_w = crop.shape[:2]
                save_yolo_label(label_path, [(cls, 0, 0, crop_w, crop_h)], crop_w, crop_h)

                detection_idx += 1
        processed += 1
        if processed % 10 == 0:
            print(f"Processed {processed} frames...")

    frame_idx += 1

cap.release()
print('Detection and saving complete.')