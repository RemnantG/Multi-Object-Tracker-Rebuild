import os 
import numpy as np 

seq = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
data_path = "data/MOT20/train"
out_path ="data/trackers/mot_challenge/MOT20-train/gt_copy/data"

os.makedirs(out_path,exist_ok=True)

for s in seq:
    gt = np.loadtxt(f"{data_path}/{s}/gt/gt.txt", delimiter=",")

    # print(gt)
    # keep only pedestrians (class 1) that are not ignored (flag 1)
    # we only need pedestrians and ignore the non-pedestrians
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]


    with open(f"{out_path}/{s}.txt","w") as f:
        for row in gt:
            frame, id , x ,y , width , height = row[:6]
            f.write(f"{int(frame)},{int(id)},{x:.2f},{y:.2f},{width:.2f},{height:.2f},-1,-1,-1,-1\n")

    print(s,"->",len(gt),"boxes")


    