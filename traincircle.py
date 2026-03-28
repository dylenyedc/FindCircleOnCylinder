from ultralytics import YOLO

def main():
    model = YOLO("yolo26n.pt")

    results = model.train(
        data="paths.yaml",
        epochs=100, 
        imgsz=640, 
        batch=16,
        project="runs/train",
        name="circle_model"  
    )

if __name__ == '__main__':
    main()