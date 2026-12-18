import numpy as np
from scipy.optimize import linear_sum_assignment

# OBJECTIVE
# The tracker has N predicted track boxes and M new detected boxes. This file
# decides which detection belongs to which track. It does it in two steps:
#   1. iou_matrix: score every (detection, track) pair by how much the boxes overlap.
#   2. associate: pick the best one-to-one pairing (Hungarian algorithm),
#      and throw away pairs whose overlap is too small.
# The tracker (step 3) calls associate() once per frame, after predict() and before update().
# Boxes are always [x1, y1, x2, y2].


def iou_matrix(dets, trks):
    # dets: M x 4, trks: N x 4  ->  M x N, entry [i, j] = IoU of dets[i] and trks[j]
    dets = np.asarray(dets, dtype=float).reshape(-1, 4)
    trks = np.asarray(trks, dtype=float).reshape(-1, 4)


    out = np.zeros((len(dets), len(trks)))
    for i in range(len(dets)):


        for j in range(len(trks)):
            ix1 = max(dets[i, 0], trks[j, 0])
            iy1 = max(dets[i, 1], trks[j, 1])
            ix2 = min(dets[i, 2], trks[j, 2])
            iy2 = min(dets[i, 3], trks[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_d = (dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1])
            area_t = (trks[j, 2] - trks[j, 0]) * (trks[j, 3] - trks[j, 1])
            union = area_d + area_t - inter
            out[i, j] = inter / union if union > 0 else 0.0
    return out


def associate(dets, trks, iou_threshold=0.3):
    # returns: matches (K x 2 array of [det_index, trk_index]),
    #          unmatched_dets (list of det indices), unmatched_trks (list of trk indices)
    dets = np.asarray(dets, dtype=float).reshape(-1, 4)

    
    trks = np.asarray(trks, dtype=float).reshape(-1, 4)


    if len(dets) == 0 or len(trks) == 0:
        return np.empty((0, 2), dtype=int), list(range(len(dets))), list(range(len(trks)))

    iou = iou_matrix(dets, trks)
    # Hungarian minimises cost, we want max IoU, so use -iou
    rows, cols = linear_sum_assignment(-iou)

    matches = []
    matched_d = set()
    matched_t = set()
    for r, c in zip(rows, cols):
        if iou[r, c] >= iou_threshold:
            matches.append([r, c])
            matched_d.add(r)
            matched_t.add(c)

    unmatched_dets = [i for i in range(len(dets)) if i not in matched_d]
    unmatched_trks = [j for j in range(len(trks)) if j not in matched_t]
    matches = np.array(matches, dtype=int).reshape(-1, 2)
    return matches, unmatched_dets, unmatched_trks
