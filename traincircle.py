import os
from ultralytics import YOLO

def main():
    model = YOLO("yolo26n.pt")
    current_dir = os.getcwd()
    project_path = os.path.join(current_dir, "runs/train")
    results = model.train(
        data="paths.yaml",
        epochs=100, 
        imgsz=640, 
        batch=16,
        project=project_path,
        name="circle_model"  
    )

if __name__ == '__main__':
    main()