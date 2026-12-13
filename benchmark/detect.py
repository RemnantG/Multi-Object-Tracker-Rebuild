import os
import time

import numpy as np
import torch
from ultralytics import YOLO


def pick_device():
    # use the Mac GPU (mps) or an NVIDIA GPU (cuda) if there is one, else the CPU
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def detect_sequences(model, image_dir, conf, imgsz, device):
    images = [f for f in sorted(os.listdir(image_dir)) if f.endswith(".jpg")]

    final_arr = []
    for frame, image in enumerate(images):
        new_path = os.path.join(image_dir, image)
        result = model(new_path, conf=conf, imgsz=imgsz, classes=[0], device=device, verbose=False)
        # it is list of image objects , one image = one result object
        # result =[image object]

        for box in result[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf_score = box.conf[0].cpu().numpy()
            cls = 0
            final_arr.append([frame + 1, x1, y1, x2, y2, conf_score, cls])

    # reshape keeps the shape (0, 7) even if nothing was detected
    return np.array(final_arr).reshape(-1, 7)


def save_detections(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, rows)


def main():
    model = YOLO("yolov8m.pt")
    device = pick_device()
    print("using device:", device)

    training_sets = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
    # training_sets = ["MOT20-01"]

    for training_set in training_sets:
        new_path = os.path.join(os.path.join("data/MOT20/train", training_set), "img1")

        start = time.time()
        seqs = detect_sequences(model, new_path, conf=0.1, imgsz=1280, device=device)
        elapsed = time.time() - start

        save_detections(seqs, f"cache/{training_set}.npy")
        print(training_set, len(seqs), "detections in", round(elapsed, 1), "seconds")


if __name__ == "__main__":
    main()
