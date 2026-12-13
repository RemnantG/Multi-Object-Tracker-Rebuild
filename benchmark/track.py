import os
import sys
import time

from common.mot_io import load_detections, detections_for_frame, xyxy_to_tlwh, write_mot



def get_tracker(name):
    # gives a brand new tracker, so nothing is remembered from the last sequence
    if name == "sort":
        # sort.py calls matplotlib.use("TkAgg") for its demo plots, this can crash on a Mac
        # we never plot, so switch that call off
        import matplotlib
        matplotlib.use = lambda *args, **kwargs: None

        from third_party.sort.sort import Sort, KalmanBoxTracker


        # sort gives ids from one counter shared by the whole class
        # reset it, or the ids carry on from the last sequence
        KalmanBoxTracker.count = 0

        # default settings: max_age=1, min_hits=3, iou_threshold=0.3
        return Sort()

    raise ValueError("unknown tracker: " + name)


def count_frames(image_dir):

    images = [img for img in os.listdir(image_dir) if img.endswith(".jpg")]

    return len(images)


def run_sequence(tracker, dets, n_frames):

    final_arr = []
    track_time = 0
    for frame in range(1,n_frames+1):
        detections = detections_for_frame(dets, frame)
        # detections is a numpy array
        start = time.time()
        out = tracker.update(detections[:,0:5])
        end = time.time()
        track_time += end - start

        out2 = xyxy_to_tlwh(out[:,:4])

        for i in range(len(out)):
            final_arr.append([frame,out[i][4],out2[i][0],out2[i][1],out2[i][2],out2[i][3]])
        
    return final_arr,track_time

    
def main():
    tracker_name = sys.argv[1] if len(sys.argv) > 1 else "sort"

    training_sets = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
    # training_sets = ["MOT20-01"]

    for training_set in training_sets:
        image_dir = f"data/MOT20/train/{training_set}/img1"
        out_path = f"data/trackers/mot_challenge/MOT20-train/{tracker_name}/data/{training_set}.txt"

        dets = load_detections(f"cache/{training_set}.npy")
        n_frames = count_frames(image_dir)
        tracker = get_tracker(tracker_name)
        rows,track_time = run_sequence(tracker,dets,n_frames)

        write_mot(rows,out_path)
        print(training_set, n_frames, "frames,", len(rows), "boxes, tracking took", round(track_time, 1), "seconds,", round(n_frames / track_time, 1), "FPS")



    
if __name__ == "__main__":
    main()
