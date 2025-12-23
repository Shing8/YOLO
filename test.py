from ultralytics import YOLO
from ultralytics.engine.results import Boxes

model=YOLO('food_processing_train/train_s/weights/best.pt')

if __name__=='__main__':
    results=model('data/images/val/chef911--2685.jpg',save=True)
    Boxes=results[0].boxes
    print(Boxes.cls)
    print(results)
