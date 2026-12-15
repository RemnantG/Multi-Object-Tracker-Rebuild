import numpy as np

# OBJECTIVE
# This file predicts where a person's box will be in the next frame,
# and corrects that guess when a real detected box arrives.
# The tracker uses it for every track: predict() first, then match, then update().
#
# BACKGROUND (you know this from state-space models in EE)
#   the state:        x = [u, v, s, r, du, dv, ds]   (a 7 x 1 column)
#       u, v  = centre of the box
#       s     = area of the box (w * h)
#       r     = aspect ratio (w / h), it has no velocity
#       du, dv, ds = how fast u, v, s change per frame
#   the model:        x_next = F x          (constant velocity: position += velocity)
#   what we see:      z = H x               (we only see [u, v, s, r], not the velocities)
#
#   predict:   x = F x
#              P = F P F^T + Q
#   update:    y = z - H x                  (the "surprise": real box minus predicted box)
#              S = H P H^T + R
#              K = P H^T S^-1               (the Kalman gain: how much to trust the new box)
#              x = x + K y
#              P = (I - K H) P
#
#   P is how unsure we are about x. Q is how much the world can surprise us each frame.
#   R is how noisy the detected box is.
#
# THE NUMBERS (the same ones SORT uses, so we can match the library SORT later)
#   F : 7x7 identity, plus 1 at [0,4], [1,5], [2,6]   (dt = 1 frame)
#   H : 4x7, the first 4 columns are the identity, the rest are zeros
#   R : 4x4 identity, then the bottom right 2x2 block times 10
#   P : 7x7 identity, then P[4:,4:] times 1000 (we do not know the velocities at the start),
#       then the whole P times 10
#   Q : 7x7 identity, then Q[-1,-1] times 0.01, then Q[4:,4:] times 0.01
#   start: x[:4] = the first box as [u, v, s, r], the velocities are 0


def xyxy_to_z(box):
    # box = [x1, y1, x2, y2]  ->  column [u, v, s, r]   (4 x 1)
    w = box[2] - box[0]
    h = box[3] - box[1]
    u = box[0] + w / 2.0
    v = box[1] + h / 2.0
    return np.array([[u], [v], [w * h], [w / h]], dtype=float)


def z_to_xyxy(x):
    # the first 4 numbers of the state [u, v, s, r]  ->  [x1, y1, x2, y2]
    s = x[2, 0]
    r = x[3, 0]
    w = np.sqrt(s * r)
    h = s / w
    return np.array([x[0, 0] - w / 2.0, x[1, 0] - h / 2.0,
                     x[0, 0] + w / 2.0, x[1, 0] + h / 2.0])


class BoxKalman:

    def __init__(self, box):
        # TODO: build F, H, R, P, Q (use the numbers above)
        # TODO: x is a 7 x 1 array of zeros, then put xyxy_to_z(box) into x[:4]
        pass

    def predict(self):
        # TODO: if the predicted area would become zero or negative (x[6] + x[2] <= 0),
        #       set the area velocity x[6] to 0 first, otherwise sqrt breaks later
        # TODO: x = F x   and   P = F P F^T + Q
        # TODO: return the predicted box as [x1, y1, x2, y2]
        pass

    def update(self, box):
        # TODO: z = xyxy_to_z(box)
        # TODO: y, S, K, then x and P (the five lines in the BACKGROUND above)
        #       use np.linalg.inv(S) for the inverse
        pass

    def get_box(self):
        # TODO: return the current state as [x1, y1, x2, y2]
        pass


# TESTS: run with   python -m deep_ocsort.kalman
if __name__ == "__main__":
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
