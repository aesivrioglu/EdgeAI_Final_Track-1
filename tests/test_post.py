"""Tests of the two state outputs on synthetic boxes and frames.

The frames are windows of one large random picture, the "ground". Moving the
window moves the camera. A vehicle is a patch that is painted on the ground
before the window is cut out (edgedet.post.demo).
"""

import cv2
import numpy as np
import pytest
import yaml

from edgedet.post import HUMAN, MOVING, NO_STATE, STATIONARY, SUITABLE, UAI, UAP, UNSUITABLE, VEHICLE, camera, demo
from edgedet.post.demo import HEIGHT, WIDTH, view
from edgedet.post.frames import FrameStates, detected_objects, draw, load_config
from edgedet.post.geometry import warp_boxes, warp_points
from edgedet.post.landing import landing_status
from edgedet.post.motion import MotionTracker

IDENTITY = np.eye(3)


@pytest.fixture(scope="module")
def config(ws) -> dict:
    return load_config(ws)


@pytest.fixture(scope="module")
def ground() -> np.ndarray:
    return demo.ground()


def test_the_class_ids_are_those_of_the_dataset(ws):
    names = yaml.safe_load((ws.repo / "configs" / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    assert names == {VEHICLE: "vehicle", HUMAN: "human", UAP: "uap", UAI: "uai"}


def test_a_free_area_inside_the_frame_is_suitable(config):
    boxes = np.array([[100, 100, 300, 300], [400, 100, 440, 120], [500, 300, 510, 330]], dtype=float)
    classes = np.array([UAP, VEHICLE, HUMAN])
    status = landing_status(boxes, classes, WIDTH, HEIGHT, config["landing"])
    assert status.tolist() == [SUITABLE, NO_STATE, NO_STATE]


def test_an_area_cut_by_the_frame_is_not_suitable(config):
    boxes = np.array([[0, 100, 150, 300], [480, 300, 639, 470], [200, 100, 300, 200]], dtype=float)
    status = landing_status(boxes, np.array([UAI, UAP, UAP]), WIDTH, HEIGHT, config["landing"])
    assert status.tolist() == [UNSUITABLE, UNSUITABLE, SUITABLE]


def test_an_object_on_the_disc_makes_the_area_unsuitable(config):
    area = [100, 100, 300, 300]
    person_on_disc = [190, 180, 205, 220]
    vehicle_at_rim = [290, 180, 350, 220]
    for other, cls in ((person_on_disc, HUMAN), (vehicle_at_rim, VEHICLE)):
        boxes = np.array([area, other], dtype=float)
        status = landing_status(boxes, np.array([UAI, cls]), WIDTH, HEIGHT, config["landing"])
        assert status.tolist() == [UNSUITABLE, NO_STATE]


def test_an_object_in_the_corner_of_the_box_is_not_on_the_disc(config):
    # The person stands inside the box of the area, but outside the disc in it.
    boxes = np.array([[100, 100, 300, 300], [102, 102, 115, 120]], dtype=float)
    status = landing_status(boxes, np.array([UAP, HUMAN]), WIDTH, HEIGHT, config["landing"])
    assert status.tolist() == [SUITABLE, NO_STATE]
    # A second landing area does not count as an object either.
    boxes = np.array([[100, 100, 300, 300], [250, 100, 450, 300]], dtype=float)
    assert landing_status(boxes, np.array([UAP, UAI]), WIDTH, HEIGHT, config["landing"]).tolist() == [SUITABLE, SUITABLE]


def test_boxes_move_with_a_homography():
    shift = np.array([[1, 0, 10], [0, 1, -5], [0, 0, 1]], dtype=float)
    assert warp_points(shift, np.array([[1.0, 2.0]])).tolist() == [[11.0, -3.0]]
    assert warp_boxes(shift, np.array([[0.0, 0.0, 4.0, 2.0]])).tolist() == [[10.0, -5.0, 14.0, -3.0]]
    # A quarter turn around the origin: the box around the turned corners.
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    assert warp_boxes(turn, np.array([[0.0, 0.0, 4.0, 2.0]])).tolist() == [[-2.0, 0.0, 0.0, 4.0]]


def test_the_camera_motion_is_recovered(ground, config):
    """A shift, a turn of 3 degrees and a change of height of 3 %, on a frame that is reduced to half."""
    first = ground[:960, :1280]
    known = np.vstack([cv2.getRotationMatrix2D((640, 480), 3, 1.03), [0, 0, 1]])
    known[:2, 2] += [25, -14]
    second = cv2.warpAffine(first, known[:2], (1280, 960))
    settings = {**config["camera"], "long_side": 640}
    none = np.zeros((0, 4))
    gray_a, scale = camera.shrink(first, 640)
    gray_b, _ = camera.shrink(second, 640)
    assert scale == 0.5
    small = camera.estimate(camera.landmarks(gray_a, none, settings), camera.landmarks(gray_b, none, settings), settings)
    found = camera.to_original(small, scale)
    points = np.array([[100, 100], [1100, 150], [640, 480], [200, 800], [1150, 850]], dtype=float)
    assert np.abs(warp_points(found, points) - warp_points(known, points)).max() < 1.5


def test_an_empty_frame_gives_no_camera_motion(ground, config):
    settings = config["camera"]
    none = np.zeros((0, 4))
    frame = camera.landmarks(camera.shrink(ground[:HEIGHT, :WIDTH], 640)[0], none, settings)
    blank = camera.landmarks(np.full((HEIGHT, WIDTH), 90, dtype=np.uint8), none, settings)
    assert camera.estimate(frame, blank, settings) is None
    assert camera.estimate(blank, frame, settings) is None


def test_points_on_vehicles_are_left_out(ground, config):
    gray, _ = camera.shrink(ground[:HEIGHT, :WIDTH], 640)
    box = np.array([[200.0, 100.0, 400.0, 300.0]])
    points = camera.landmarks(gray, box, config["camera"]).points
    inside = (points[:, 0] > 200) & (points[:, 0] < 400) & (points[:, 1] > 100) & (points[:, 1] < 300)
    assert len(points) > 100 and not inside.any()


def run_video(ground, config, parked, driving_start, speed, frames, camera_step=(12, 5)):
    """Fly over the ground and return the states of every frame.

    One vehicle is parked. The other one drives by `speed` pixels a frame to
    the right, or stands if speed is 0. The camera moves by `camera_step`.
    """
    states = FrameStates(config)
    history = []
    for t in range(frames):
        corner = (100 + camera_step[0] * t, 60 + camera_step[1] * t)
        driving = (driving_start[0] + speed * t, driving_start[1])
        frame, boxes = view(ground, corner, [parked, driving])
        history.append(states.update(frame, boxes, np.array([VEHICLE, VEHICLE])))
    return history


def test_a_parked_vehicle_is_stationary_and_a_driving_one_is_moving(ground, config):
    history = run_video(ground, config, parked=(500, 300), driving_start=(300, 380), speed=6, frames=8)
    landing, motion = history[-1]
    assert landing.tolist() == [NO_STATE, NO_STATE]
    assert motion.tolist() == [STATIONARY, MOVING]
    # The first frame has nothing to compare with, so both start as stationary.
    assert history[0][1].tolist() == [STATIONARY, STATIONARY]
    # The parked vehicle is never called moving, although it shifts by 13 pixels a frame in the image.
    assert all(motion[0] == STATIONARY for _, motion in history)


def test_without_the_camera_motion_a_parked_vehicle_looks_moving(config):
    """The same flight with the camera motion ignored: the tracker is told that the camera stands still."""
    tracker = MotionTracker(config["motion"])
    for t in range(8):
        parked = np.array([[400.0 - 12 * t, 240.0 - 5 * t, 440.0 - 12 * t, 260.0 - 5 * t]])
        state = tracker.update(parked, IDENTITY if t else None, WIDTH, HEIGHT)
    assert state.tolist() == [MOVING]


def test_a_vehicle_that_stops_becomes_stationary(config):
    tracker = MotionTracker(config["motion"])
    window = config["motion"]["window"]
    x = 100.0
    for t in range(6):
        x += 8
        state = tracker.update(np.array([[x, 200, x + 40, 220]]), IDENTITY if t else None, WIDTH, HEIGHT)
    assert state.tolist() == [MOVING]
    # It stands from now on. The state changes when the whole window shows no shift.
    seen = [tracker.update(np.array([[x, 200, x + 40, 220]]), IDENTITY, WIDTH, HEIGHT)[0] for _ in range(window)]
    assert seen[: window - 1] == [MOVING] * (window - 1) and seen[-1] == STATIONARY


def test_a_vehicle_cut_by_the_frame_is_not_judged(config):
    """A parked car enters the frame. Its visible part grows, so the centre of its box moves."""
    tracker = MotionTracker(config["motion"])
    for t in range(6):
        visible = 10.0 + 6 * t
        state = tracker.update(np.array([[0.0, 200.0, visible, 220.0]]), IDENTITY if t else None, WIDTH, HEIGHT)
        assert state.tolist() == [STATIONARY]


def test_a_lost_frame_keeps_the_states(ground, config):
    states = FrameStates(config)
    for t in range(12):
        corner = (100 + 12 * t, 60 + 5 * t)
        frame, boxes = view(ground, corner, [(500, 300), (300 + 6 * t, 380)])
        if t == 7:
            # The frame is lost: a gray image without detections.
            states.update(np.full_like(frame, 90), np.zeros((0, 4)), np.zeros(0))
            continue
        landing, motion = states.update(frame, boxes, np.array([VEHICLE, VEHICLE]))
        if t == 8:
            # No camera motion is known for this frame. The tracks are found again and keep their states.
            assert motion.tolist() == [STATIONARY, MOVING]
    assert motion.tolist() == [STATIONARY, MOVING]


def test_people_and_areas_have_no_motion_state(ground, config):
    states = FrameStates(config)
    frame, vehicle = view(ground, (100, 60), [(300, 300)])
    boxes = np.concatenate([vehicle, [[400, 100, 410, 130]], [[50, 250, 150, 350]]])
    landing, motion = states.update(frame, boxes, np.array([VEHICLE, HUMAN, UAI]))
    assert motion.tolist() == [STATIONARY, NO_STATE, NO_STATE]
    assert landing.tolist() == [NO_STATE, NO_STATE, SUITABLE]


def test_the_result_has_the_fields_of_the_specification():
    boxes = np.array([[10.26, 20.0, 50.0, 40.0], [100.0, 100.0, 300.0, 300.0]])
    objects = detected_objects(boxes, np.array([VEHICLE, UAP]), np.array([NO_STATE, SUITABLE]), np.array([MOVING, NO_STATE]))
    assert objects[0] == {
        "cls": "0",
        "landing_status": "-1",
        "motion_status": "1",
        "top_left_x": 10.3,
        "top_left_y": 20.0,
        "bottom_right_x": 50.0,
        "bottom_right_y": 40.0,
    }
    assert (objects[1]["cls"], objects[1]["landing_status"], objects[1]["motion_status"]) == ("2", "1", "-1")


def test_the_states_can_be_drawn(ground):
    frame, vehicle = view(ground, (100, 60), [(300, 300)])
    boxes = np.concatenate([vehicle, [[400, 100, 410, 130]], [[50, 250, 150, 350]]])
    picture = draw(frame, boxes, np.array([VEHICLE, HUMAN, UAI]), np.array([-1, -1, 0]), np.array([1, -1, -1]))
    assert picture.shape == frame.shape and (picture != frame).any()
    assert not np.shares_memory(picture, frame)


def test_the_synthetic_flight_gives_the_known_states(config):
    frames = list(demo.with_states(demo.flight(frames=8), config))
    assert len(frames) == 8
    image, boxes, classes, landing, motion = frames[-1]
    assert image.shape == (HEIGHT, WIDTH, 3) and classes.tolist() == [VEHICLE, VEHICLE]
    assert motion.tolist() == [STATIONARY, MOVING] and landing.tolist() == [NO_STATE, NO_STATE]
    sheet = demo.contact_sheet(frames[-3:], columns=2, width=320)
    assert sheet.shape == (2 * 240, 2 * 320, 3)


def test_a_detector_and_the_frames_of_a_video_are_joined(config, tmp_path):
    """The frames of one video are found by their name, and a detector function gives their boxes."""
    folder = tmp_path / "images" / "test"
    folder.mkdir(parents=True)
    for number, (image, _, _) in enumerate(demo.flight(frames=3), start=1):
        cv2.imwrite(str(folder / f"landing_video-a_{number:06d}.jpg"), image)
    cv2.imwrite(str(folder / "landing_video-b_000001.jpg"), image)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp_path), "test": "images/test"}), encoding="utf-8")
    paths = demo.video_frames(tmp_path / "data.yaml", "test", "video-a")
    assert [path.name for path in paths] == [f"landing_video-a_{n:06d}.jpg" for n in (1, 2, 3)]

    def detect(image):
        return np.array([[100.0, 100.0, 300.0, 300.0]]), np.array([UAP])

    frames = list(demo.with_states(demo.detections(detect, paths), config))
    assert len(frames) == 3 and frames[0][0].shape == (HEIGHT, WIDTH, 3)
    assert frames[-1][3].tolist() == [SUITABLE] and frames[-1][4].tolist() == [NO_STATE]
