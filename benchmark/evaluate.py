import sys
import runpy
import numpy as np

# this is the template for TrackEval-> it was for old versions of Numpy
np.float = float
np.int = int

tracker_name = sys.argv[1] if len(sys.argv) > 1 else "gt_copy"

sys.argv = [
    "run_mot_challenge.py",
    "--BENCHMARK", "MOT20",
    "--SPLIT_TO_EVAL", "train",
    "--TRACKERS_TO_EVAL", tracker_name,
    "--METRICS", "HOTA", "CLEAR", "Identity",
    "--GT_FOLDER", "data/gt/mot_challenge",
    "--TRACKERS_FOLDER", "data/trackers/mot_challenge",
    "--USE_PARALLEL", "False",
    "--PRINT_CONFIG", "False",
]
runpy.run_path("third_party/TrackEval/scripts/run_mot_challenge.py", run_name="__main__")