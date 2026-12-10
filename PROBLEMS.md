# Problems Log

Major and conceptual problems hit while building this project: what caused them and how they were fixed.

| # | Problem | Cause | Fix | Status |
|---|---------|-------|-----|--------|
| 1 | Local folder and GitHub went out of sync; GitHub showed a broken folder link | Ran `git init` in the parent folder of a cloned repo, creating a nested repo that pushed a submodule pointer to the same remote | Re-cloned from GitHub. `git clone` already creates the repo, so never run `git init` inside or above a clone | Fixed |
| 2 | NumPy install failed when building from source | System Python was 3.14, too new for the older NumPy and for the PyTorch/BoxMOT stack | Recreated the venv with Python 3.11 and installed NumPy 2.x without a version pin | Fixed |
| 3 | TrackEval is incompatible with modern NumPy (`np.float`, `np.int` removed) | TrackEval uses aliases deprecated in NumPy 1.20 and removed in 1.24 | Set `np.float = float` and `np.int = int` at the top of `benchmark/evaluate.py` before running TrackEval (do not touch `np.bool`: it still exists in NumPy 2, and overwriting it breaks NumPy) | Open |

## Template

| # | Problem | Cause | Fix | Status |
|---|---------|-------|-----|--------|
