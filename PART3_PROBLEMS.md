# Part 3 Problems Log

Major and conceptual problems hit while building Deep OC-SORT from scratch (Part 3): what caused them and how they were fixed. The benchmark problems are in `PROBLEMS.md`.

| # | Problem | Cause | Fix | Status |
|---|---------|-------|-----|--------|
| 1 | `predict()` returned `nan` for a box that was shrinking fast | The area guard (`x[6] + x[2] <= 0`) ran after `x = F x`, so the area was already negative and the square root in the box conversion failed. The three basic tests never shrink a box, so they did not catch it | Run the guard before the matrix product | Fixed |
| 2 | Tracks were created or moved in the wrong places in `Sort.update` | Two mistakes with the same cause, not being clear when a track may change: a new track was updated in the frame it was born (counting a match it never had), and the output loop called `predict()` again, moving every box twice and breaking the counters | Each track is predicted once per frame, updated only when matched, and the output step only reads `kf.get_box()` | Fixed |
| 3 | After one frame every matched track disappeared and the track list became `None` | The delete step looped over unmatched tracks only, and used `self.tracks = self.tracks.extend(...)`, but `list.extend` changes the list and returns `None` | Apply the delete rule to the whole list in one pass with a list comprehension, after the output is built | Fixed |
| 4 | A test expected a track to show up right after a gap, and failed on a correct tracker | In SORT a track that was missed has its `hit_streak` reset, and a new track starts at 0, so both stay hidden until `min_hits` matches in a row (3 frames after a gap, 4 for a new track) | Changed the test to feed enough frames, which matches the library behaviour | Fixed |
