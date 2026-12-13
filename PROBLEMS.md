# Problems Log

Major and conceptual problems hit while building this project: what caused them and how they were fixed.

| # | Problem | Cause | Fix | Status |
|---|---------|-------|-----|--------|
| 1 | Local folder and GitHub went out of sync; GitHub showed a broken folder link | Ran `git init` in the parent folder of a cloned repo, creating a nested repo that pushed a submodule pointer to the same remote | Re-cloned from GitHub. `git clone` already creates the repo, so never run `git init` inside or above a clone | Fixed |
| 2 | NumPy install failed when building from source | System Python was 3.14, too new for the older NumPy and for the PyTorch/BoxMOT stack | Recreated the venv with Python 3.11 and installed NumPy 2.x without a version pin | Fixed |
| 3 | TrackEval is incompatible with modern NumPy (`np.float`, `np.int` removed) | TrackEval uses aliases deprecated in NumPy 1.20 and removed in 1.24 | Set `np.float = float` and `np.int = int` at the top of `benchmark/evaluate.py` before running TrackEval (do not touch `np.bool`: it still exists in NumPy 2, and overwriting it breaks NumPy) | Fixed |
| 4 | A perfect copy of the ground truth did not score 100 in TrackEval | Raw `gt.txt` also holds rows with flag 0 (static people, reflections: classes 7 and 11) that a tracker should not output. Unfiltered, all four sequences gave HOTA 97.36 and 62,481 false positives (MOT20-01 alone: HOTA 90.85, FP 4,203) | Keep only rows with `flag == 1` and `class == 1` in `benchmark/converter.py`; the copy now scores 100 | Fixed |
| 5 | Detections could be saved under the wrong frame numbers with no error | The frame number is the position in the image list, and `os.listdir` returns files in arbitrary order. A Mac `.DS_Store` file in the folder would also crash YOLO | Sort the list and keep only `.jpg` files in `benchmark/detect.py` | Fixed in code; not yet checked on real images |
| 6 | YOLO cannot run, so there is no `cache/MOT20-01.npy` | Ultralytics and PyTorch are not installed: the install is large and the connection is too weak (a partial install was cancelled) | Either install later, or run `detect.py` on Colab/Kaggle and copy the `.npy` file into `cache/` | Open |
| 7 | `xyxy_to_tlwh` returned wrong numbers and raised no error | Cached rows start with the frame number, so a box is columns 1 to 4. The first version sliced `[2:6]` of a row, which starts at `y1`: the test box gave `[200, 150, 120, 149.1]` instead of `[100, 200, 50, 120]`. `abs()` on width and height would also hide swapped columns | The function now takes only an `(N, 4)` array of corners and picks columns with `[:, i]`; `width = x2 - x1`, `height = y2 - y1`. The caller slices off the extra columns first | Fixed |
| 8 | The tracking loop was written inside the I/O file (`to_tracker`) | It returned nothing, stopped at the last detection so empty frames at the end never reached the tracker, passed rows that still held the frame number, and called the tracker as a function instead of `.update()`. Detecting frames by walking the table with two counters also needed sorted data | Removed. `detections_for_frame` filters one frame with a boolean mask, and the loop will go in `benchmark/track.py`, over the real frame count | Fixed |

## Template

| # | Problem | Cause | Fix | Status |
|---|---------|-------|-----|--------|
