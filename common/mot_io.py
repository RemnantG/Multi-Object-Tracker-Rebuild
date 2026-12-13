import os
import numpy as np

def load_detections(path):
    # for one dataset
    detects = np.load(path)

    return detects

def detections_for_frame(dets,frame):
    # True for every row whose frame column matches
    mask = dets[:, 0] == frame

    # keep those rows, and columns 1 to 6: x1,y1,x2,y2,conf,cls
    return dets[mask, 1:7]

def xyxy_to_tlwh(detect):
    # detect = [[x1,y1,x2,y2],[],[]]

    # detect = (N,4)


    x1 = detect[:,0]
    y1 = detect[:,1]
    x2 = detect[:,2]
    y2 = detect[:,3]

    width = x2 - x1
    height = y2 - y1

    new_detect = np.transpose(np.vstack((x1,y1,width,height)))

    return new_detect

def write_mot(rows,out_path):
    # make the folder part of the path if it is missing
    os.makedirs(os.path.dirname(out_path), exist_ok=True)


    with open(out_path,"w") as f:
        for row in rows:
            frame, track_id, left, top, width, height = row

            # frame and id are whole numbers, the box values get 2 decimals,
            # and the last four columns are always -1
            f.write(f"{int(frame)},{int(track_id)},{left:.2f},{top:.2f},{width:.2f},{height:.2f},-1,-1,-1,-1\n")

