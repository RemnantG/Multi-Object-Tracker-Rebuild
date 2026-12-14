import os
import sys
import time

import cv2

from common.mot_io import load_detections, detections_for_frame, xyxy_to_tlwh, write_mot



def get_tracker(name, setting=None):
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
        # for sort the optional setting is max_age, only changed when a number is given on the command line
        if setting is None:
            return Sort()
        return Sort(max_age=int(setting))
    elif name == "ocsort":
        from boxmot import OcSort, OcSortConfig
        return OcSort(OcSortConfig(det_thresh=0.1, min_conf=0.1))
    elif name == "bytetrack":
        # bytetrack uses two rounds of matching:
        # round 1 uses boxes with conf >= track_thresh (default 0.6), only these can start new tracks
        # round 2 uses boxes between min_conf and track_thresh, only to save tracks we already have
        # min_conf=0.1 means it sees every box in the cache, same as the other trackers
        # for bytetrack the optional setting is track_thresh, for example 0.3
        from boxmot import ByteTrack, ByteTrackConfig
        track_thresh = 0.6 if setting is None else float(setting)
        return ByteTrack(ByteTrackConfig(min_conf=0.1, track_thresh=track_thresh))
    elif name == "deepsort":
        # deepsort looks at the picture: for every box it cuts out the person and a small
        # network (mobilenet) turns that crop into a list of numbers (the appearance)
        # then it matches boxes by position and by appearance
        # half=False so the numbers are full precision
        # settings are the library defaults: max_age=30, n_init=3 (like min_hits=3)
        # on the Mac there is no cuda, so this stays on the cpu (very slow, about 11 boxes per second)
        # on Kaggle with a GPU the appearance network runs on the GPU
        import torch
        use_gpu = torch.cuda.is_available()
        from deep_sort_realtime.deepsort_tracker import DeepSort
        return DeepSort(max_age=30, n_init=3, embedder="mobilenet", embedder_gpu=use_gpu, half=False)

    raise ValueError("unknown tracker: " + name)


def count_frames(image_dir):

    images = [img for img in os.listdir(image_dir) if img.endswith(".jpg")]

    return len(images)


def run_sequence(tracker_name,tracker, dets, n_frames, image_dir=None):

    final_arr = []
    track_time = 0
    for frame in range(1,n_frames+1):
        detections = detections_for_frame(dets, frame)
        # detections is a numpy array

        if tracker_name == "deepsort":
            # reading the picture is not part of the tracker, so it is done before the timer
            image = cv2.imread(os.path.join(image_dir, f"{frame:06d}.jpg"))
            # deepsort wants ([left, top, width, height], conf, class) for every box
            raw = []
            for d in detections:
                raw.append(([d[0], d[1], d[2]-d[0], d[3]-d[1]], d[4], "person"))

            # here the timer includes making the crops and the appearance numbers,
            # because that work is part of deepsort
            start = time.time()
            tracks = tracker.update_tracks(raw, frame=image)
            end = time.time()
            track_time += end - start

            # the list also has tracks that are not confirmed yet or were not seen in this frame
            # keep only confirmed tracks that got a box in this frame, like the other trackers
            for t in tracks:
                if t.is_confirmed() and t.time_since_update == 0:
                    l, top, w, h = t.to_ltwh()
                    final_arr.append([frame, t.track_id, l, top, w, h])

            # deepsort is slow, so show that it is alive (this is outside the timer)
            if frame % 200 == 0:
                print("  frame", frame, "of", n_frames, flush=True)
            continue

        start = time.time()
        if tracker_name in ("ocsort", "bytetrack"):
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
    # optional second word on the command line, one setting for the tracker:
    #   python -m benchmark.track sort 30         -> sort with max_age=30
    #   python -m benchmark.track bytetrack 0.3   -> bytetrack with track_thresh=0.3
    setting = sys.argv[2] if len(sys.argv) > 2 else None
    if setting == "none":
        setting = None

    # the output folder is named after the run, so a new run does not overwrite an old one
    run_name = tracker_name
    if setting is not None:
        if tracker_name == "sort":
            run_name = f"sort_age{setting}"
        elif tracker_name == "bytetrack":
            run_name = f"bytetrack_thr{setting}"

    training_sets = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
    # optional third word: run only one sequence, for a quick test, for example
    #   python -m benchmark.track deepsort none MOT20-01
    # (TrackEval needs all four sequences, so a full run must not use this)
    if len(sys.argv) > 3:
        training_sets = [sys.argv[3]]

    for training_set in training_sets:
        image_dir = f"data/MOT20/train/{training_set}/img1"
        out_path = f"data/trackers/mot_challenge/MOT20-train/{run_name}/data/{training_set}.txt"

        dets = load_detections(f"cache/{training_set}.npy")
        n_frames = count_frames(image_dir)
        tracker = get_tracker(tracker_name, setting)
        rows,track_time = run_sequence(tracker_name,tracker,dets,n_frames,image_dir)

        write_mot(rows,out_path)
        print(training_set, n_frames, "frames,", len(rows), "boxes, tracking took", round(track_time, 1), "seconds,", round(n_frames / track_time, 1), "FPS")



    
if __name__ == "__main__":
    main()
