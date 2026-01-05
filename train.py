"""
YOLOv8 Training Script
This script trains a YOLOv8 model on your custom dataset
"""

from ultralytics import YOLO

def train_yolo():
    # Load a pretrained YOLOv8 model (nano, small, medium, large, or xlarge)
    model = YOLO('yolov8n.pt')  # yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
    
    # Train the model
    results = model.train(
        data='data.yaml',           # path to dataset config
        epochs=100,                 # number of training epochs
        imgsz=640,                  # image size
        batch=16,                   # batch size
        name='yolov8_custom',       # experiment name
        patience=50,                # early stopping patience
        save=True,                  # save checkpoints
        device=0,                   # GPU device (0 for first GPU, 'cpu' for CPU)
        workers=8,                  # number of worker threads
        project='runs/train',       # project directory
        exist_ok=True,              # overwrite existing experiment
        pretrained=True,            # use pretrained weights
        optimizer='auto',           # optimizer (SGD, Adam, AdamW, auto)
        verbose=True,               # verbose output
        seed=42,                    # random seed for reproducibility
        deterministic=True,         # deterministic mode
        single_cls=False,           # train as single-class dataset
        rect=False,                 # rectangular training
        cos_lr=False,               # cosine learning rate scheduler
        close_mosaic=10,            # disable mosaic augmentation for final epochs
        resume=False,               # resume training from last checkpoint
        amp=True,                   # Automatic Mixed Precision training
        fraction=1.0,               # dataset fraction to train on
        profile=False,              # profile ONNX and TensorRT speeds
        freeze=None,                # freeze layers (list or int)
        lr0=0.01,                   # initial learning rate
        lrf=0.01,                   # final learning rate factor
        momentum=0.937,             # SGD momentum/Adam beta1
        weight_decay=0.0005,        # optimizer weight decay
        warmup_epochs=3.0,          # warmup epochs
        warmup_momentum=0.8,        # warmup initial momentum
        warmup_bias_lr=0.1,         # warmup initial bias lr
        box=7.5,                    # box loss gain
        cls=0.5,                    # cls loss gain
        dfl=1.5,                    # dfl loss gain
        pose=12.0,                  # pose loss gain (pose models only)
        kobj=1.0,                   # keypoint obj loss gain (pose models only)
        label_smoothing=0.0,        # label smoothing epsilon
        nbs=64,                     # nominal batch size
        hsv_h=0.015,                # HSV-Hue augmentation
        hsv_s=0.7,                  # HSV-Saturation augmentation
        hsv_v=0.4,                  # HSV-Value augmentation
        degrees=0.0,                # rotation augmentation
        translate=0.1,              # translation augmentation
        scale=0.5,                  # scale augmentation
        shear=0.0,                  # shear augmentation
        perspective=0.0,            # perspective augmentation
        flipud=0.0,                 # vertical flip augmentation
        fliplr=0.5,                 # horizontal flip augmentation
        mosaic=1.0,                 # mosaic augmentation probability
        mixup=0.0,                  # mixup augmentation probability
        copy_paste=0.0,             # copy-paste augmentation probability
    )
    
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"Best model saved at: runs/train/yolov8_custom/weights/best.pt")
    print(f"Last model saved at: runs/train/yolov8_custom/weights/last.pt")
    
    return results

def validate_model(model_path='runs/train/yolov8_custom/weights/best.pt'):
    """Validate the trained model"""
    model = YOLO(model_path)
    results = model.val(data='data.yaml')
    return results

def export_model(model_path='runs/train/yolov8_custom/weights/best.pt', format='onnx'):
    """Export the model to different formats"""
    model = YOLO(model_path)
    model.export(format=format)  # onnx, torchscript, coreml, tflite, etc.
    print(f"Model exported to {format} format")

if __name__ == '__main__':
    # Train the model
    train_yolo()
    
    # Optional: Validate the model after training
    # validate_model()
    
    # Optional: Export the model
    # export_model(format='onnx')
