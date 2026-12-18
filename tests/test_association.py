import numpy as np
from deep_ocsort.association import iou_matrix, associate

# TESTS for deep_ocsort/association.py
# run from the repo root with:   python -m tests.test_association

# 1. identical boxes -> IoU 1, far apart -> IoU 0, half overlap -> 1/3
a = np.array([[0, 0, 10, 10]])
assert np.isclose(iou_matrix(a, a)[0, 0], 1.0)
assert np.isclose(iou_matrix(a, np.array([[50, 50, 60, 60]]))[0, 0], 0.0)
assert np.isclose(iou_matrix(a, np.array([[5, 0, 15, 10]]))[0, 0], 1 / 3)
print("test 1 ok: iou values")

# 2. two tracks, detections given in the opposite order -> matched crosswise
trks = np.array([[0, 0, 10, 10], [100, 100, 110, 110]])
dets = np.array([[101, 101, 111, 111], [1, 1, 11, 11]])
m, ud, ut = associate(dets, trks)
assert sorted(map(tuple, m)) == [(0, 1), (1, 0)], m
assert ud == [] and ut == []
print("test 2 ok: crosswise matching")

# 3. a new far-away detection stays unmatched, a track with no detection stays unmatched
dets = np.array([[1, 1, 11, 11], [500, 500, 510, 510]])
m, ud, ut = associate(dets, trks)
assert sorted(map(tuple, m)) == [(0, 0)], m
assert ud == [1] and ut == [1]
print("test 3 ok: unmatched lists")

# 4. empty inputs do not crash
m, ud, ut = associate(np.empty((0, 4)), trks)
assert len(m) == 0 and ud == [] and ut == [0, 1]
print("test 4 ok: empty detections")
