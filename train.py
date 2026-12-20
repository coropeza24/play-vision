"""Fine-tune YOLO on football footage.

Stock COCO weights find people well but miss the football and can't tell
players from referees. Fine-tuning on a labelled football dataset fixes that.

Dataset format: standard YOLO (images/ + labels/ + data.yaml). Class names
should include some of: player, referee, football (or ball). Good starting
points are public football player-detection datasets on Roboflow Universe or
Kaggle (export as "YOLOv8/YOLO11" format), or label 200-500 frames of your
own film with CVAT / Label Studio / Roboflow.

    python train.py --data datasets/football/data.yaml --epochs 80 --model yolo11s.pt
    # then in the app sidebar set weights to runs/detect/football/weights/best.pt
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolo11s.pt", help="starting weights")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=1280, help="large: the ball is tiny")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu', or 'mps' on Apple silicon")
    ap.add_argument("--name", default="football")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                name=a.name, patience=20, mosaic=1.0, close_mosaic=10, degrees=0.0, fliplr=0.5)
    metrics = model.val()
    print("mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)


if __name__ == "__main__":
    main()
