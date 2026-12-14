# Multi-Object Tracking on MOT20

This project tracks people in crowded videos. A tracker has to follow each person from frame to frame and keep their ID the same. I test different trackers on the MOT20 dataset, then build one of them (Deep OC-SORT) myself.

> I first built this during CAIC Summer of Tech (Jun-Aug 2026). I lost the code, so I am rebuilding it here in Dec 2026.

## What is in this project

- **Part 1: Benchmark.** Run existing trackers (SORT, DeepSORT, OC-SORT, ByteTrack, StrongSORT, Deep OC-SORT) on the same YOLO detections and compare their scores.
- **Part 2: Deep OC-SORT from scratch.** Write the best tracker myself, using the paper, and check it against the library version.

## Status

Work in progress.

- [x] Scoring setup works (a perfect copy of the answer key scores 100)
- [x] Helper functions for reading boxes and writing results (`common/mot_io.py`)
- [x] YOLO detections for all four sequences (ran `detect.py` on Colab and Kaggle, saved in `cache/`)
- [x] Tracking loop with SORT written (`benchmark/track.py`)
- [x] SORT scored on the YOLO detections (MOT20-01, see results below)
- [x] SORT scored on all four sequences
- [x] BoxMOT, deep-sort-realtime and supervision installed
- [ ] All library trackers added to `track.py` + results table
- [ ] Deep OC-SORT from scratch

## Results so far

Detector: YOLOv8m, conf 0.1, image size 1280. All numbers are also saved in `results/benchmark_results.csv`.

| Tracker | Sequence | HOTA | IDF1 | MOTA | ID switches | IDs made (real) |
|---------|----------|------|------|------|-------------|-----------------|
| SORT | MOT20-01 | 42.77 | 51.11 | 48.12 | 207 | 293 (74) |
| SORT | MOT20-02 | 35.30 | 43.20 | 44.84 | 1,133 | 1,507 (270) |
| SORT | MOT20-03 | 37.12 | 51.73 | 53.31 | 2,224 | 3,496 (702) |
| SORT | MOT20-05 | 21.82 | 26.71 | 33.47 | 5,535 | 6,902 (1,169) |
| **SORT** | **All four** | **29.62** | **37.36** | **40.77** | 9,099 | 12,198 (2,215) |
| OC-SORT (BoxMOT defaults) | MOT20-01 | 44.25 | 55.18 | 46.92 | 148 | 152 (74) |
| OC-SORT (BoxMOT defaults) | MOT20-02 | 38.03 | 48.84 | 44.24 | 763 | 734 (270) |
| OC-SORT (BoxMOT defaults) | MOT20-03 | 41.98 | 63.34 | 52.32 | 775 | 1,234 (702) |
| OC-SORT (BoxMOT defaults) | MOT20-05 | 27.75 | 38.82 | 34.20 | 1,614 | 2,145 (1,169) |
| **OC-SORT** | **All four** | **34.42** | **48.20** | **40.80** | 3,300 | 4,265 (2,215) |
| SORT, max_age=30 | MOT20-01 | 45.74 | 57.68 | 48.55 | 141 | 170 (74) |
| SORT, max_age=30 | MOT20-02 | 38.35 | 49.43 | 45.25 | 742 | 815 (270) |
| SORT, max_age=30 | MOT20-03 | 42.62 | 64.24 | 54.17 | 713 | 1,306 (702) |
| SORT, max_age=30 | MOT20-05 | 27.92 | 38.64 | 34.67 | 1,587 | 2,255 (1,169) |
| **SORT, max_age=30** | **All four** | **34.79** | **48.52** | **41.74** | 3,183 | 4,546 (2,215) |

**SORT with `max_age=30` scores as well as OC-SORT** (HOTA 34.79 against 34.42, IDF1 48.52 against 48.20). So almost all of OC-SORT's gain over plain SORT came from remembering lost tracks for longer (`max_age` 30 instead of 1), not from the OC-SORT algorithm itself. OC-SORT made a few less IDs (4,265 against 4,546) but also more false positives (51,111 against 45,403). OC-SORT here uses BoxMOT's default settings and has not been tuned.

### Why are the scores low?

The scores are low, but the scoring is not broken. A perfect copy of the answer key scores 100, so a low score means the tracker or the detector is the problem. There are two reasons.

1. **The detector misses most people.** YOLO finds only about 35% of the real people over all four sequences, and only 28% on MOT20-05, the most crowded one. MOT20-05 has up to about 250 people in a frame, but YOLO gives about 96 boxes per frame. A tracker cannot follow a person that was never detected, so this limit hits every tracker, not only SORT. Why YOLO misses them:
   - It is trained on COCO (normal photos), not on dense crowds.
   - Many people are very small in a 1920-pixel frame.
   - YOLO deletes boxes that overlap a stronger box (NMS), which can delete real people standing behind each other.
   - MOT20 counts people who are heavily hidden, and some of them are almost impossible to detect.
2. **SORT forgets people quickly.** Its `max_age` is 1, so a person hidden for two frames gets a new ID. It made 12,198 IDs for 2,215 real people. The better trackers are meant to fix this part.

For a comparison, MOT20's own public detections gave HOTA 45.6 on MOT20-01 with SORT, against 42.77 with my YOLO boxes. So YOLO is a bit worse than the detections that come with the dataset, but not by a lot.

**All trackers are run on these same YOLOv8m boxes** (conf 0.1, image size 1280). I did not change the detector to make the scores look better. The benchmark compares trackers on the same boxes, so one weak detector affects all of them the same way. A detector trained on crowds would probably help the most, but that is a separate project. A newer YOLO (YOLO26) or other settings (NMS, image size) are options for later. If I change the detector, I will re-run all four sequences and every tracker, so they all still see the same boxes.

## How the pieces fit together

1. **YOLO** finds the people in each frame (boxes, no IDs yet). It runs once and the boxes are saved in `cache/`, so every tracker gets exactly the same boxes.
2. **A tracker** links the boxes across frames and gives each person an ID. `benchmark/track.py` loops over the frames, gives the tracker one frame of boxes at a time, and times only the tracker's `update()` call.
3. **TrackEval** compares the tracker's output with the correct answer (`gt.txt`) and gives scores like HOTA and IDF1.

## Setup

You need Python 3.11.

```bash
git clone https://github.com/RemnantG/Multi-Object-Tracker-Rebuild.git
cd Multi-Object-Tracker-Rebuild

python3.11 -m venv .venv
source .venv/bin/activate
pip install numpy scipy opencv-python tqdm pandas

# needed by SORT (its file imports these)
pip install filterpy scikit-image matplotlib

# the YOLO detector (a big download)
pip install ultralytics

# the official scoring code
git clone https://github.com/JonathonLuiten/TrackEval third_party/TrackEval

# the SORT tracker
git clone https://github.com/abewley/sort third_party/sort

# the other trackers (BoxMOT also installs PyTorch, a big download)
pip install boxmot deep-sort-realtime supervision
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
python benchmark/converter.py
python benchmark/evaluate.py
```

A perfect copy should get 100 for HOTA, IDF1 and MOTA. If it does, the setup is correct, so a low score later means the tracker is the problem.

## Run the benchmark

Run these from the main folder of the repo:

```bash
python benchmark/detect.py              # YOLO on every frame, saves cache/<sequence>.npy (I ran this on Colab and Kaggle)
python -m benchmark.track sort          # runs SORT, saves the tracker output file
python benchmark/evaluate.py sort       # scores it with TrackEval
```

- YOLO is slow on my laptop, so I ran `detect.py` on Google Colab (free GPU). When I hit the Colab limit I finished on Kaggle, then downloaded the `.npy` files into `cache/`.
- Run `track.py` with `-m` (as in the command above) and from the repo folder. `python benchmark/track.py` fails with "No module named common", because Python then starts inside `benchmark/` and cannot see `common/`. `detect.py` and `evaluate.py` run as normal scripts.
- `detect.py` and `track.py` have a `training_sets` list at the top of `main()`. It has all four sequences. For a quick test, use only `MOT20-01`.
- TrackEval needs an output file for every sequence in the seqmap file. If only MOT20-01 is tracked, either track all four sequences or make a seqmap with just MOT20-01 while testing (then put the four names back).

## Folders

```
benchmark/     scripts for Part 1 (converter.py, evaluate.py, detect.py, track.py)
common/        helpers shared by both parts (mot_io.py: read the boxes, write the results)
cache/         saved YOLO boxes (not on GitHub)
results/       results table (benchmark_results.csv)
data/          MOT20 dataset and tracker outputs (not on GitHub)
third_party/   TrackEval and SORT (not on GitHub)
PROBLEMS.md    problems I ran into and how I fixed them
```

## Tools used

- [MOT20](https://motchallenge.net/data/MOT20/): crowded pedestrian videos with the correct answers
- [TrackEval](https://github.com/JonathonLuiten/TrackEval): official scoring code for MOT
- [BoxMOT](https://github.com/mikel-brostrom/boxmot): ready-made trackers (OC-SORT, ByteTrack, StrongSORT, Deep OC-SORT). installed (version 26.0.0), not added to `track.py` yet
- [SORT](https://github.com/abewley/sort): the first tracker, used as the baseline
- [deep-sort-realtime](https://pypi.org/project/deep-sort-realtime/): DeepSORT (BoxMOT does not have it)
- [supervision](https://github.com/roboflow/supervision): has a ByteTrack too, installed
- YOLO (Ultralytics): person detector
