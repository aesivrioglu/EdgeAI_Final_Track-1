"""Motion state of the vehicles over a sequence of frames.

A vehicle is followed from frame to frame as a track. Each track remembers
where the centre of its box was in the last frames. These centres are redrawn
into every new frame with the homography of the camera motion
(edgedet.post.camera). For a vehicle that stands on the ground they all fall on
one point, however the camera moves. For a vehicle that drives they form a line.

The shift of a track is the distance between its oldest remembered centre c_old
and its current centre c_now, in units of the box size:

    shift = |c_now - c_old| / sqrt(box width * box height)

The state follows two rules:

- moving (1) as soon as the shift reaches `min_shift`,
- stationary (0) when the track has stayed below `min_shift` for a whole
  window of `window` frames.

In between the track keeps its state. A new track starts as stationary.

A box that is cut by the frame says nothing about motion. Its centre is the
centre of the visible part, and that moves over the vehicle while the camera
moves. Such a frame is not remembered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from edgedet.post import MOVING, STATIONARY
from edgedet.post.geometry import centers, sizes, touches_edge, warp_boxes, warp_points


@dataclass
class Track:
    """One vehicle that is followed over the frames.

    box: its last box, in the pixels of the current frame.
    path: the centres of its box in the last frames, oldest first, in the pixels of the current frame.
    state: 0 stationary, 1 moving.
    missed: number of frames since the detector last found it.
    """

    box: np.ndarray
    path: list[np.ndarray] = field(default_factory=list)
    state: int = STATIONARY
    missed: int = 0


def match(tracks: list[Track], boxes: np.ndarray, max_jump: float) -> dict[int, int]:
    """Pair the boxes of the new frame with the tracks and return {box index: track index}.

    The pairs are made in the order of the distance between the centres, the
    nearest first. A pair is allowed up to a distance of `max_jump` box sizes
    of the track. Each box and each track is used once.
    """
    if not tracks or not len(boxes):
        return {}
    last = np.array([track.box for track in tracks])
    distance = np.linalg.norm(centers(last)[:, None] - centers(boxes)[None], axis=2) / sizes(last)[:, None]
    pairs, used = {}, set()
    for flat in np.argsort(distance, axis=None):
        track, box = divmod(int(flat), len(boxes))
        if distance[track, box] > max_jump:
            break
        if track not in used and box not in pairs:
            pairs[box] = track
            used.add(track)
    return pairs


class MotionTracker:
    """Follows the vehicles of a video and gives each one its motion state."""

    def __init__(self, config: dict):
        """`config` is the part `motion` of configs/post.yaml."""
        self.config = config
        self.tracks: list[Track] = []

    def update(self, boxes: np.ndarray, homography: np.ndarray | None, width: int, height: int) -> np.ndarray:
        """Take the vehicle boxes of the next frame and return their motion states, shape (n,).

        homography: camera motion from the last frame to this one in original
        pixels. None if it is unknown, as in the first frame.
        """
        config = self.config
        for track in self.tracks:
            if homography is None:
                # Without the camera motion the old centres cannot be redrawn. The state is kept.
                track.path.clear()
            else:
                track.box = warp_boxes(homography, track.box[None])[0]
                track.path = list(warp_points(homography, np.array(track.path).reshape(-1, 2)))

        pairs = match(self.tracks, boxes, config["max_jump"])
        cut = touches_edge(boxes, width, height, config["edge_margin"] * max(width, height))
        states = np.full(len(boxes), STATIONARY)
        new_tracks = []
        for i, box in enumerate(boxes):
            if i in pairs:
                track = self.tracks[pairs[i]]
                track.box, track.missed = box, 0
            else:
                track = Track(box)
                new_tracks.append(track)
            if cut[i]:
                track.path.clear()
            else:
                track.path = [*track.path, centers(box[None])[0]][-(config["window"] + 1) :]
                self._decide(track)
            states[i] = track.state

        # A track without a box waits for a few frames, in case the detector missed the vehicle.
        found = set(pairs.values())
        for index, track in enumerate(self.tracks):
            if index not in found:
                track.missed += 1
        self.tracks = [track for track in self.tracks if track.missed <= config["max_missed"]] + new_tracks
        return states

    def _decide(self, track: Track) -> None:
        """Set the state of a track from the centres it remembers."""
        if len(track.path) < 2:
            return
        shift = np.linalg.norm(track.path[-1] - track.path[0]) / sizes(track.box[None])[0]
        if shift >= self.config["min_shift"]:
            track.state = MOVING
        elif len(track.path) == self.config["window"] + 1:
            track.state = STATIONARY
