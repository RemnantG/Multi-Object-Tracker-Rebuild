# Multi-Object Tracking on MOT20

This project tracks people in crowded videos. A tracker has to follow each person from frame to frame and keep their ID the same. I test different trackers on the MOT20 dataset, then build one of them (Deep OC-SORT) myself.

> I first built this during CAIC Summer of Tech (Jun-Aug 2026). I lost the code, so I am rebuilding it here in Dec 2026.

## What is in this project

- **Part 1: Benchmark.** Run existing trackers (SORT, DeepSORT, OC-SORT, ByteTrack, StrongSORT, Deep OC-SORT) on the same YOLO detections and compare their scores.
- **Part 2: Deep OC-SORT from scratch.** Write the best tracker myself, using the paper, and check it against the library version.

## Status

Work in progress.

- [x] Scoring setup works (a perfect copy of the answer key scores 100)
- [ ] YOLO detections for every frame
- [ ] SORT baseline
- [ ] All library trackers + results table
- [ ] Deep OC-SORT from scratch

## How the pieces fit together

1. **YOLO** finds the people in each frame (boxes, no IDs yet).
2. **A tracker** links the boxes across frames and gives each person an ID.
3. **TrackEval** compares the tracker's output with the correct answer (`gt.txt`) and gives scores like HOTA and IDF1.

## Setup

You need Python 3.11.

```bash
git clone https://github.com/RemnantG/Multi-Object-Tracker-Rebuild.git
cd Multi-Object-Tracker-Rebuild

python3.11 -m venv .venv
source .venv/bin/activate
pip install numpy scipy opencv-python tqdm pandas

# the official scoring code
git clone https://github.com/JonathonLuiten/TrackEval third_party/TrackEval
```

Download the MOT20 dataset (about 5 GB) from [motchallenge.net](https://motchallenge.net/data/MOT20/):

```bash
mkdir -p data
curl -L -C - -o data/MOT20.zip https://motchallenge.net/data/MOT20.zip
unzip -q data/MOT20.zip -d data/
```

The `data/` folder is not uploaded to GitHub because it is too big.

## Check that the scoring works

TrackEval needs the answer files in a certain folder layout:

```bash
for s in 01 02 03 05; do
  mkdir -p data/gt/mot_challenge/MOT20-train/MOT20-$s/gt
  cp data/MOT20/train/MOT20-$s/gt/gt.txt data/gt/mot_challenge/MOT20-train/MOT20-$s/gt/
  cp data/MOT20/train/MOT20-$s/seqinfo.ini data/gt/mot_challenge/MOT20-train/MOT20-$s/
done

mkdir -p data/gt/mot_challenge/seqmaps
printf "name\nMOT20-01\nMOT20-02\nMOT20-03\nMOT20-05\n" > data/gt/mot_challenge/seqmaps/MOT20-train.txt
```

Then make a fake "perfect tracker" from the answer key and score it:

```bash
python benchmark/gt_to_mot.py
python benchmark/evaluate.py
```

A perfect copy should get 100 for HOTA, IDF1 and MOTA. If it does, the setup is correct, so a low score later means the tracker is the problem.

## Folders

```
benchmark/     scripts for Part 1 (gt_to_mot.py, evaluate.py, more coming)
data/          MOT20 dataset (not on GitHub)
third_party/   TrackEval (not on GitHub)
PROBLEMS.md    problems I ran into and how I fixed them
```

## Tools used

- [MOT20](https://motchallenge.net/data/MOT20/): crowded pedestrian videos with the correct answers
- [TrackEval](https://github.com/JonathonLuiten/TrackEval): official scoring code for MOT
- [BoxMOT](https://github.com/mikel-brostrom/boxmot): ready-made trackers (coming in the next steps)
- YOLO (Ultralytics): person detector (coming in the next steps)
