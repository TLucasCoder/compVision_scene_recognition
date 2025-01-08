from ultralytics import YOLO

model = YOLO("yolo11m-cls.pt")

results = model.train(data="C:\\Users\\sk5g22\\Desktop\\Comp3204-CW2\\src\\run3Classifier\\swin\\data", epochs=100, imgsz=256)