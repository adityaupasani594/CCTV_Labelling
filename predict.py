"""
YOLOv8 Inference Script
This script runs inference on images/videos using your trained YOLOv8 model
"""

from ultralytics import YOLO
import cv2
from pathlib import Path

def predict_image(model_path='runs/train/yolov8_custom/weights/best.pt', 
                  source='path/to/image.jpg',
                  conf=0.25):
    """
    Run prediction on an image or video
    
    Args:
        model_path: path to trained model weights
        source: path to image, video, directory, or webcam (0)
        conf: confidence threshold
    """
    # Load the trained model
    model = YOLO(model_path)
    
    # Run inference
    results = model.predict(
        source=source,
        conf=conf,              # confidence threshold
        iou=0.45,               # NMS IoU threshold
        imgsz=640,              # image size
        save=True,              # save results
        save_txt=True,          # save results as txt
        save_conf=True,         # save confidence scores
        save_crop=False,        # save cropped predictions
        show=False,             # show results (set True for display)
        stream=False,           # stream inference results
        verbose=True,           # verbose output
        project='runs/predict', # project directory
        name='exp',             # experiment name
        exist_ok=True,          # overwrite existing experiment
        half=False,             # use FP16 inference
        device=0,               # GPU device (0 for first GPU, 'cpu' for CPU)
    )
    
    # Process results
    for r in results:
        # Print detection summary
        print(f"\nDetections in {r.path}:")
        print(f"Number of objects: {len(r.boxes)}")
        
        # Get boxes, classes, and confidence scores
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            print(f"  - {r.names[cls]}: {conf:.2f} at {xyxy}")
    
    print(f"\nResults saved to: runs/predict/exp")
    return results

def predict_webcam(model_path='runs/train/yolov8_custom/weights/best.pt', conf=0.25):
    """Run real-time prediction on webcam"""
    model = YOLO(model_path)
    
    # Run inference on webcam (source=0 for default camera)
    results = model.predict(
        source=0,
        conf=conf,
        show=True,              # display results
        stream=True,            # stream mode for continuous inference
    )
    
    for r in results:
        pass  # results are displayed in real-time

if __name__ == '__main__':
    # Example: Predict on a single image
    # predict_image(source='path/to/your/image.jpg')
    
    # Example: Predict on a video
    # predict_image(source='path/to/your/video.mp4')
    
    # Example: Predict on a directory of images
    # predict_image(source='path/to/images/')
    
    # Example: Real-time webcam prediction
    # predict_webcam()
    
    print("Update the source path and uncomment the desired prediction mode")
