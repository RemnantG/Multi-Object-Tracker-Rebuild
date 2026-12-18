

import numpy as np
from deep_ocsort.kalman import BoxKalman
from deep_ocsort.association import associate

# OBJECTIVE
# This is plain SORT, built from our own Kalman filter and association.
# It is called once per frame with that frame's detected boxes, and it returns
# the boxes that belong to confirmed tracks, each with a track ID.
# Later steps (OC-SORT parts, appearance) are added on top of this file,
# so first it must score the same as the library SORT (HOTA about 29.6 on the four sequences).
#
# ONE FRAME, IN ORDER (this order is the whole algorithm)
#   1. predict()    every existing track moves its box forward one frame
#   2. associate()  match detections to the predicted boxes (IoU, Hungarian)
#   3. update()     each matched track corrects itself with its detection
#   4. new tracks   every unmatched detection starts a new Track with a new ID
#   5. delete       tracks not matched for more than max_age frames are removed
#   6. output       tracks that were matched THIS frame and are confirmed
#
# THE COUNTERS (the exact SORT rules, so we can match the library)
#   time_since_update : frames since the last match.
#                       In predict(): += 1.   In update(): = 0.
#   hit_streak        : matches in a row.
#                       In update(): += 1.    In predict(): if time_since_update > 0 (before the += 1) set it to 0.
#   output rule       : time_since_update < 1  and  (hit_streak >= min_hits  or  frame_count <= min_hits)
#                       (the "frame_count <= min_hits" part lets tracks show up in the first frames of a video)
#   delete rule       : time_since_update > max_age
#   IDs start at 1 and go up by 1 for every new Track, never reused.


class Track:

    def __init__(self, box, track_id):
        self.kf = BoxKalman(box)
        self.id = track_id
        self.time_since_update = 0
        self.hit_streak = 0


    def predict(self):
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1


        out = self.kf.predict()
        return out


    def update(self, box):
        
        self.kf.update(box)
        self.time_since_update = 0
        self.hit_streak += 1


class Sort:

    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.frame_count=0
        self.next_id = 1 


    def update(self, dets):
        self.frame_count += 1 
        
        predicted = [t.predict() for t in self.tracks] 
        association = associate(dets[:,:4],predicted,self.iou_threshold)

        matches = association[0]
        unmatched_dets = association[1] 
        unmatched_trks = association[2]

        for match in matches:
            # match = [r,c]
            # r is det , c is track 
            trk = self.tracks[match[1]]
            det = dets[match[0]]
            trk.update(det[:4])

        for unmatched in unmatched_dets:
            track = Track(dets[unmatched][:4],track_id=self.next_id)
            self.tracks.append(track)
            self.next_id+=1

        output = []
        for track in self.tracks:
            
            if track.time_since_update < 1 and (track.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                box = track.kf.get_box()
                output.append([box[0], box[1], box[2], box[3], track.id])

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        if len(output) == 0:
            return np.empty((0, 5))
        return np.array(output)

        # dets: N x 5 array [x1, y1, x2, y2, conf]  (N can be 0)
        # returns: K x 5 array [x1, y1, x2, y2, id]
