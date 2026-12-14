import os
import sys
import time

from common.mot_io import load_detections, detections_for_frame, xyxy_to_tlwh, write_mot



def get_tracker(name, max_age=None):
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
        # max_age is only changed when a number is given on the command line
        if max_age is None:
            return Sort()
        return Sort(max_age=max_age)
    elif name == "ocsort":
        from boxmot import OcSort, OcSortConfig
        return OcSort(OcSortConfig(det_thresh=0.1, min_conf=0.1))

    raise ValueError("unknown tracker: " + name)


def count_frames(image_dir):

    images = [img for img in os.listdir(image_dir) if img.endswith(".jpg")]

    return len(images)


def run_sequence(tracker_name,tracker, dets, n_frames,):

    final_arr = []
    track_time = 0
    for frame in range(1,n_frames+1):
        detections = detections_for_frame(dets, frame)
        # detections is a numpy array
        start = time.time()
        if tracker_name=="ocsort":
            out = tracker.update(detections)
        elif tracker_name == "sort":
            out = tracker.update(detections[:,0:5])

        end = time.time()
        track_time += end - start

        # no tracks in this frame, nothing to write
        if len(out) == 0:
            continue

        out2 = xyxy_to_tlwh(out[:,:4])

        for i in range(len(out)):
            final_arr.append([frame,out[i][4],out2[i][0],out2[i][1],out2[i][2],out2[i][3]])
        
    return final_arr,track_time

    
def main():
    tracker_name = sys.argv[1] if len(sys.argv) > 1 else "sort"
    # optional second word on the command line: max_age, for example  python -m benchmark.track sort 30
    max_age = int(sys.argv[2]) if len(sys.argv) > 2 else None

    # the output folder is named after the run, so a new run does not overwrite an old one
    run_name = tracker_name
    if max_age is not None:
        run_name = f"{tracker_name}_age{max_age}"

    training_sets = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
    # training_sets = ["MOT20-01"]

    for training_set in training_sets:
        image_dir = f"data/MOT20/train/{training_set}/img1"
        out_path = f"data/trackers/mot_challenge/MOT20-train/{run_name}/data/{training_set}.txt"

        dets = load_detections(f"cache/{training_set}.npy")
        n_frames = count_frames(image_dir)
        tracker = get_tracker(tracker_name, max_age)
        rows,track_time = run_sequence(tracker_name,tracker,dets,n_frames)

        write_mot(rows,out_path)
        print(training_set, n_frames, "frames,", len(rows), "boxes, tracking took", round(track_time, 1), "seconds,", round(n_frames / track_time, 1), "FPS")



    
if __name__ == "__main__":
    main()
