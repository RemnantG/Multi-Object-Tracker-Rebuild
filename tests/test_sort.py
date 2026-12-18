import numpy as np
from deep_ocsort.sort import Sort

# TESTS for deep_ocsort/sort.py
# run from the repo root with:   python -m tests.test_sort

def box(x, y=100.0):
    return [x, y, x + 50.0, y + 100.0, 0.9]

# 1. one box moving right: same ID in every frame, and it is output in every frame
s = Sort()
ids = []
for f in range(12):
    out = s.update(np.array([box(100.0 + 5 * f)]))
    assert len(out) == 1, (f, out)
    ids.append(int(out[0, 4]))
assert len(set(ids)) == 1, ids
print("test 1 ok: one box keeps one ID")

# 2. two boxes far apart: two different IDs, both stable
s = Sort()
seen = {}
for f in range(12):
    out = s.update(np.array([box(100.0 + 5 * f, 100.0), box(800.0 - 5 * f, 600.0)]))
    assert len(out) == 2, (f, out)
    for row in out:
        key = "left" if row[0] < 400 else "right"
        seen.setdefault(key, set()).add(int(row[4]))
assert len(seen["left"]) == 1 and len(seen["right"]) == 1 and seen["left"] != seen["right"], seen
print("test 2 ok: two boxes, two stable IDs")

# 3. max_age=1: missing for 1 frame keeps the ID, missing for 3 frames gives a new ID
#    (a track is hidden until it has min_hits matches in a row: 3 frames after a gap, 4 frames for a brand new track)
s = Sort(max_age=1)
for f in range(6):
    out = s.update(np.array([box(100.0)]))
first_id = int(out[0, 4])
s.update(np.empty((0, 5)))
for f in range(3):
    out = s.update(np.array([box(100.0)]))
assert len(out) == 1 and int(out[0, 4]) == first_id, out
for f in range(3):
    s.update(np.empty((0, 5)))
for f in range(4):
    out = s.update(np.array([box(100.0)]))
assert len(out) == 1 and int(out[0, 4]) != first_id, out
print("test 3 ok: short gap keeps the ID, long gap makes a new one")

# 4. empty frames from the start do not crash
s = Sort()
out = s.update(np.empty((0, 5)))
assert out.shape == (0, 5), out.shape
print("test 4 ok: empty frame")
