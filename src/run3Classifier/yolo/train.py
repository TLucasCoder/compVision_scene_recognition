from ultralytics import YOLO

model = YOLO("yolo11m-cls.pt")

results = model.train(data="./data", epochs=100, imgsz=256) # this folder is created by me and contrains the training data split into two folders, "train" and "val". 9:1 split.