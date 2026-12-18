import numpy as np
from deep_ocsort.kalman import BoxKalman, xyxy_to_z, z_to_xyxy

# TESTS for deep_ocsort/kalman.py
# run from the repo root with:   python -m tests.test_kalman

# 1. converting a box to z and back must give the same box
b = np.array([100.0, 100.0, 150.0, 200.0])
back = z_to_xyxy(xyxy_to_z(b))
assert np.allclose(b, back), back
print("test 1 ok: box -> z -> box")

# 2. a box moving 5 pixels right every frame: after 10 frames the next
#    predicted box should be about 5 pixels further right
kf = BoxKalman(b)
last = b
for i in range(1, 11):
    kf.predict()
    last = b + np.array([5.0 * i, 0, 5.0 * i, 0])
    kf.update(last)
pred = kf.predict()
print("last box:", last, "predicted next box:", pred)
assert abs(pred[0] - (last[0] + 5.0)) < 0.5, pred
assert abs(pred[1] - last[1]) < 0.5, pred
print("test 2 ok: it learned the speed")

# 3. a box that does not move should be predicted in the same place
kf = BoxKalman(b)
for i in range(10):
    kf.predict()
    kf.update(b)
pred = kf.predict()
assert np.allclose(pred, b, atol=0.5), pred
print("test 3 ok: a still box stays still")
