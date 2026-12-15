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
        Id = np.identity(7,dtype=float)
        Id[0,4] = 1
        Id[1,5] = 1 
        Id[2,6] = 1 
        self.F = Id 

        Id2 = np.identity(4,dtype=float)
        temp = np.zeros((4,3))
        self.H = np.hstack((Id2,temp))

        Id3 = np.identity(4,dtype=float)
        Id3[2:,2:] = Id3[2:,2:]*10
        self.R = Id3

        Id4 = np.identity(7,dtype=float)
        Id4[4:,4:] = 1000*Id4[4:,4:]
        Id4 = 10*Id4
        self.P = Id4

        Id5 = np.identity(7,dtype=float)
        Id5[-1,-1] = 0.01*Id5[-1,-1]
        Id5[4:,4:] = 0.01*Id5[4:,4:]
        self.Q = Id5

        temp2 = np.zeros((7,1))
        # box = [x1, y1, x2, y2]  ->  column [u, v, s, r]   (4 x 1)
        temp2[:4] = xyxy_to_z(box)
        self.x = temp2


    def predict(self):
        
        if self.x[6] + self.x[2] <=0: self.x[6] = 0
        self.x = np.matmul(self.F,self.x)
        
        self.P = np.matmul(np.matmul(self.F,self.P),np.transpose(self.F)) + self.Q
        return z_to_xyxy(self.x)

    def update(self, box):
        z= xyxy_to_z(box)
        self.y = z - np.matmul(self.H,self.x)
        self.S = np.matmul(np.matmul(self.H,self.P),np.transpose(self.H)) + self.R
        self.K = np.matmul(np.matmul(self.P,np.transpose(self.H)),np.linalg.inv(self.S))
        self.x = self.x + np.matmul(self.K,self.y)
        self.P = self.P - np.matmul(np.matmul(self.K,self.H),self.P)

    def get_box(self):

        return z_to_xyxy(self.x)
