"""Pedestrian detection, stereo distance and proximity alerts on KITTI raw stereo sequences.

Expected layout (KITTI raw, "synced+rectified" + "calibration" archives extracted as is):

    data/KITTI_raw/<date>/calib_cam_to_cam.txt
    data/KITTI_raw/<date>/<date>_drive_<id>_sync/image_02/data/0000000000.png
    data/KITTI_raw/<date>/<date>_drive_<id>_sync/image_03/data/0000000000.png
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.depth_estimation import load_projections, triangulate
from src.stereo_matching import compute_sgbm

FPS = 10.0  # KITTI raw sequences are recorded at 10 Hz.
GREEN, ORANGE, RED = (60, 200, 60), (0, 165, 255), (0, 0, 255)
DETECTION_FIELDS = ("frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "confidence",
                    "distance_m", "approach_speed_mps", "track_hits", "kind")
CONFIRMED = 3  # a pedestrian counts once it has been seen on at least this many frames
TRACKER_VERSION = 2  # stored in analysis.json; older analyses are re-tracked without new detection


# ---------------------------------------------------------------- sequences

def _sync_folders(root):
    """Sequence folders at any depth, so that extra folders created by unzipping do not matter."""
    folders = {}
    for folder in sorted(Path(root).rglob("*_drive_*_sync")):
        if folder.is_dir() and (folder / "image_02").is_dir():
            folders.setdefault(folder.name, folder)
    return list(folders.values())


def _calibrations(root):
    """calib_cam_to_cam.txt files indexed by recording date (e.g. 2011_09_26)."""
    found = {}
    for path in sorted(Path(root).rglob("calib_cam_to_cam.txt")):
        found.setdefault(path.parent.name[:10], path)
    return found


def find_sequences(root):
    """Return every complete KITTI raw sequence found under root, sorted by name."""
    calibrations = _calibrations(root)
    sequences = []
    for folder in _sync_folders(root):
        left, right = folder / "image_02" / "data", folder / "image_03" / "data"
        calibration = calibrations.get(folder.name[:10])
        if left.is_dir() and right.is_dir() and calibration:
            frames = sorted(path.name for path in left.glob("*.png") if (right / path.name).is_file())
            if frames:
                sequences.append({"name": folder.name, "folder": folder,
                                  "calibration": calibration, "frames": frames})
    return sorted(sequences, key=lambda sequence: sequence["name"])


def missing_parts(root):
    """Describe incomplete sequences (missing calibration or right camera) to help the user."""
    calibrations = _calibrations(root)
    problems = []
    for folder in _sync_folders(root):
        if folder.name[:10] not in calibrations:
            problems.append(f"{folder.name} : calibration manquante ({folder.name[:10]}_calib.zip)")
        for camera in ("image_02", "image_03"):
            if not (folder / camera / "data").is_dir():
                problems.append(f"{folder.name} : dossier {camera}/data manquant")
    return problems


# ---------------------------------------------------------------- detection

DETECTOR = "retinanet_resnet50_fpn_v2"  # stored in analysis.json; another detector means a new analysis


class PedestrianDetector:
    """RetinaNet (ResNet-50 FPN v2, torchvision) pre-trained on COCO, run on CPU.

    The weights (about 150 MB) are downloaded once into cache_dir (models/torchvision).
    """

    def __init__(self, cache_dir, confidence=0.4):
        import torch
        from torchvision.models.detection import (RetinaNet_ResNet50_FPN_V2_Weights,
                                                  retinanet_resnet50_fpn_v2)

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(cache_dir))
        weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1
        self.model = retinanet_resnet50_fpn_v2(weights=weights, score_thresh=confidence).eval()
        categories = weights.meta["categories"]
        self.person = categories.index("person")
        self.wheels = {categories.index("bicycle"), categories.index("motorcycle")}
        self.torch = torch

    def __call__(self, image):
        """Persons as (box, score, kind); kind is "cycliste" when the person rides a two-wheeler."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        with self.torch.inference_mode():
            result = self.model([tensor])[0]
        boxes = result["boxes"].round().int().tolist()
        scores = result["scores"].tolist()
        labels = result["labels"].tolist()
        wheels = [box for box, label in zip(boxes, labels) if label in self.wheels]
        return [(tuple(box), float(score), "cycliste" if rides(box, wheels) else "pieton")
                for box, score, label in zip(boxes, scores, labels) if label == self.person]


def needs_analysis(destination, step):
    """True when no analysis exists for this step or it was made with another detector (e.g. YOLO)."""
    path = Path(destination) / "analysis.json"
    if not path.is_file() or not (Path(destination) / "detections.csv").is_file():
        return True
    meta = json.loads(path.read_text())
    return meta.get("step") != step or meta.get("detector") != DETECTOR


def rides(person, wheels, min_cover=0.3):
    """A person is a cyclist when a bicycle/motorcycle lies largely inside the lower part of the box."""
    x1, y1, x2, y2 = person
    lower = (x1, y1 + (y2 - y1) // 3, x2, y2 + (y2 - y1) // 4)
    for box in wheels:
        width = max(0, min(lower[2], box[2]) - max(lower[0], box[0]))
        height = max(0, min(lower[3], box[3]) - max(lower[1], box[1]))
        if width * height >= min_cover * (box[2] - box[0]) * (box[3] - box[1]):
            return True
    return False


def box_distance(distance_map, box, min_pixels=20):
    """Median distance inside the central part of the box (limits background pixels)."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    inner = distance_map[y1 + height // 5:y2 - height // 5, x1 + width // 4:x2 - width // 4]
    values = inner[np.isfinite(inner)]
    return round(float(np.median(values)), 2) if values.size >= min_pixels else None


def iou(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return overlap / max(1, area(first) + area(second) - overlap)


def appearance(image, box):
    """Colour signature of a person: hue/saturation histogram of the centre of the box."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])
    w, h = x2 - x1, y2 - y1
    crop = image[y1 + h // 6:y2 - h // 6, x1 + w // 5:x2 - w // 5]
    if crop.size == 0:
        return None
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1).flatten()


def similarity(first, second):
    """1 = same colours, 0 = completely different (Bhattacharyya); neutral when unknown."""
    if first is None or second is None:
        return 0.6
    return 1.0 - float(cv2.compareHist(first, second, cv2.HISTCMP_BHATTACHARYYA))


class Tracker:
    """Keeps the same identifier for a person across frames.

    Each track predicts its next box with its recent motion (the car moves, so boxes shift). A
    detection is matched with a track when the boxes overlap or their centres are close, the colours
    look alike and the stereo distances are consistent. Tracks survive up to 3 s without detection
    (occlusion behind a parked car, missed detections) and the search area widens while they are lost.
    """

    def __init__(self, max_missing=30, min_similarity=0.35):
        self.tracks = {}
        self.next_id = 1
        self.max_missing = max_missing
        self.min_similarity = min_similarity

    @staticmethod
    def _predicted(track, frame):
        gap = min(5, frame - track["last_frame"])
        return tuple(value + speed * gap for value, speed in zip(track["box"], track["velocity"]))

    def _score(self, track, frame, detection):
        gap = frame - track["last_frame"]
        predicted, box = self._predicted(track, frame), detection["box"]
        height_a, height_b = predicted[3] - predicted[1], box[3] - box[1]
        if not 0.5 <= height_b / max(1, height_a) <= 2.0:
            return None
        if detection["distance"] is not None and track["distance"] is not None:
            allowed = max(3.0, 0.3 * track["distance"]) + 1.5 * gap
            if abs(detection["distance"] - track["distance"]) > allowed:
                return None
        colours = similarity(track["hist"], detection["hist"])
        if colours < self.min_similarity:
            return None
        overlap = iou(predicted, box)
        if overlap >= 0.1:
            return (0.5 + 0.5 * overlap) * colours
        centre_gap = np.hypot((predicted[0] + predicted[2] - box[0] - box[2]) / 2,
                              (predicted[1] + predicted[3] - box[1] - box[3]) / 2) / max(height_a, height_b, 1)
        limit = min(3.0, 0.8 + 0.2 * (gap - 1))
        return 0.5 * (1 - centre_gap / limit) * colours if centre_gap < limit else None

    def update(self, frame, detections):
        """detections: dicts with box, distance and hist. Returns one identifier per detection."""
        pairs = []
        for track_id, track in self.tracks.items():
            for index, detection in enumerate(detections):
                score = self._score(track, frame, detection)
                if score is not None:
                    pairs.append((score, track_id, index))
        assigned, used_tracks = {}, set()
        for _, track_id, index in sorted(pairs, reverse=True):
            if index not in assigned and track_id not in used_tracks:
                assigned[index] = track_id
                used_tracks.add(track_id)
        for index, detection in enumerate(detections):
            box = detection["box"]
            if index in assigned:
                track = self.tracks[assigned[index]]
                gap = max(1, frame - track["last_frame"])
                motion = [(new - old) / gap for new, old in zip(box, track["box"])]
                track["velocity"] = [0.5 * old + 0.5 * new for old, new in zip(track["velocity"], motion)]
                if detection["hist"] is not None:
                    track["hist"] = (detection["hist"] if track["hist"] is None
                                     else 0.7 * track["hist"] + 0.3 * detection["hist"])
            else:
                assigned[index] = self.next_id
                self.tracks[self.next_id] = {"history": [], "hits": 0, "velocity": [0.0] * 4,
                                             "hist": detection["hist"], "distance": None}
                self.next_id += 1
            track = self.tracks[assigned[index]]
            track.update(box=box, last_frame=frame)
            if detection["distance"] is not None:
                track["distance"] = detection["distance"]
            track["hits"] += 1
        self.tracks = {key: track for key, track in self.tracks.items()
                       if frame - track["last_frame"] <= self.max_missing}
        return [assigned[index] for index in range(len(detections))]

    def hits(self, track_id):
        return self.tracks[track_id]["hits"]

    def approach_speed(self, track_id, time_s, distance, window=0.5):
        """Speed (m/s) at which the pedestrian gets closer to the camera, > 0 when approaching."""
        history = self.tracks[track_id]["history"]
        if distance is not None:
            history.append((time_s, distance))
        del history[:-12]
        if len(history) < 3:
            return None
        recent = float(np.median([value for _, value in history[-3:]]))
        older = [(moment, value) for moment, value in history if time_s - moment >= window]
        if not older:
            return None
        moment, _ = older[-1]
        past = float(np.median([value for when, value in history if abs(when - moment) <= 0.15]))
        return round((past - recent) / (time_s - moment), 2)


# ---------------------------------------------------------------- analysis

def analyse_sequence(sequence, detector, destination, step=1, max_frames=None, progress=None):
    """Detect pedestrians on every frame, estimate their distance and save detections.csv."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cameras = load_projections(sequence["calibration"])
    frames = sequence["frames"][::step][:max_frames]
    rows = []
    start = time.perf_counter()
    for position, name in enumerate(frames):
        frame = sequence["frames"].index(name)
        time_s = round(frame / FPS, 2)
        left = cv2.imread(str(sequence["folder"] / "image_02" / "data" / name))
        right = cv2.imread(str(sequence["folder"] / "image_03" / "data" / name))
        if left is None or right is None:
            raise ValueError(f"Image illisible : {sequence['name']} / {name}")
        _, distance_map = triangulate(compute_sgbm(left, right), *cameras)
        for box, score, kind in detector(left):
            rows.append((frame, time_s, "", *box, round(score, 3), box_distance(distance_map, box), "",
                         "", kind))
        if progress:
            progress(position + 1, len(frames))
    with (destination / "detections.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(DETECTION_FIELDS)
        writer.writerows(rows)
    meta = {"sequence": sequence["name"], "frames": [sequence["frames"].index(name) for name in frames],
            "step": step, "detector": DETECTOR, "analysis_s": round(time.perf_counter() - start, 1)}
    (destination / "analysis.json").write_text(json.dumps(meta, indent=2))
    track_detections(sequence, destination)
    return destination


def save_detections(destination, rows):
    with (Path(destination) / "detections.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(DETECTION_FIELDS)
        writer.writerows([[("" if row[key] is None else row[key]) for key in DETECTION_FIELDS]
                          for row in rows])


def track_detections(sequence, destination, progress=None):
    """(Re)compute identifiers, number of sightings and approach speeds from the saved detections.

    Only images are re-read (no detector, no SGBM), so improving the tracker never needs a new analysis.
    """
    destination = Path(destination)
    meta = json.loads((destination / "analysis.json").read_text())
    rows = load_detections(destination)
    by_frame = {}
    for row in rows:
        by_frame.setdefault(row["frame"], []).append(row)
    tracker = Tracker()
    for position, frame in enumerate(meta["frames"]):
        current = by_frame.get(frame, [])
        if current:
            image = cv2.imread(str(sequence["folder"] / "image_02" / "data" / sequence["frames"][frame]))
            detections = [{"box": (row["x1"], row["y1"], row["x2"], row["y2"]), "distance": row["distance_m"],
                           "hist": appearance(image, (row["x1"], row["y1"], row["x2"], row["y2"]))}
                          for row in current]
            for row, track_id in zip(current, tracker.update(frame, detections)):
                row["track_id"] = track_id
                row["approach_speed_mps"] = tracker.approach_speed(track_id, row["time_s"], row["distance_m"])
                row["track_hits"] = tracker.hits(track_id)
        if progress:
            progress(position + 1, len(meta["frames"]))
    save_detections(destination, rows)
    meta["tracker"] = TRACKER_VERSION
    (destination / "analysis.json").write_text(json.dumps(meta, indent=2))
    return rows


def load_detections(destination):
    with (Path(destination) / "detections.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["track_hits"] = row.get("track_hits", CONFIRMED)  # files made before these columns
        row["kind"] = row.get("kind") or "pieton"
        for key in ("frame", "track_id", "x1", "y1", "x2", "y2", "track_hits"):
            row[key] = int(row[key]) if row[key] not in ("", "None", None) else None
        for key in ("time_s", "confidence", "distance_m", "approach_speed_mps"):
            row[key] = float(row[key]) if row[key] not in ("", "None") else None
    return rows


def track_kinds(rows, share=0.4):
    """One kind per track: a track is a cyclist when at least 40 % of its detections ride a bike."""
    counts = {}
    for row in rows:
        total, cyclist = counts.get(row["track_id"], (0, 0))
        counts[row["track_id"]] = (total + 1, cyclist + (row["kind"] == "cycliste"))
    return {track_id: "cycliste" if cyclist >= share * total else "pieton"
            for track_id, (total, cyclist) in counts.items()}


def display_numbers(rows):
    """Consecutive numbers 1, 2, 3... for confirmed people (seen on >= 3 frames), in order of appearance.

    Short-lived detections keep no number, so the numbering has no gaps.
    """
    seen, first = {}, {}
    for row in rows:
        seen[row["track_id"]] = max(seen.get(row["track_id"], 0), row["track_hits"])
        first.setdefault(row["track_id"], row["frame"])
    confirmed = sorted((frame, track_id) for track_id, frame in first.items() if seen[track_id] >= CONFIRMED)
    return {track_id: number for number, (_, track_id) in enumerate(confirmed, start=1)}


def alert_level(row, threshold, min_speed=1.0):
    """danger: closer than the threshold; warning: approaching fast within twice the threshold.

    A pedestrian seen on a single frame never raises an alert (filters isolated false detections).
    """
    distance, speed = row["distance_m"], row["approach_speed_mps"]
    if distance is None:
        return "inconnu"
    if row.get("track_hits", CONFIRMED) < 2:
        return "normal"
    if distance < threshold:
        return "danger"
    if speed is not None and speed >= min_speed and distance < 2 * threshold:
        return "attention"
    return "normal"


# ---------------------------------------------------------------- rendering

def _label(image, text, origin, color, scale=0.55):
    (width, height), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = origin
    y = max(height + base + 2, y)
    cv2.rectangle(image, (x, y - height - base - 2), (x + width + 4, y + 2), color, -1)
    cv2.putText(image, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2,
                cv2.LINE_AA)


def draw_frame(image, rows, threshold, sequence_name, frame, time_s, kinds=None, numbers=None):
    colors = {"danger": RED, "attention": ORANGE}
    closest = None
    for row in rows:
        level = alert_level(row, threshold)
        color = colors.get(level, GREEN)
        box = (row["x1"], row["y1"], row["x2"], row["y2"])
        cv2.rectangle(image, box[:2], box[2:], color, 3 if level == "danger" else 2)
        distance = row["distance_m"]
        kind = (kinds or {}).get(row["track_id"], row["kind"])
        number = row["track_id"] if numbers is None else numbers.get(row["track_id"])
        text = (f"#{number} " if number is not None else "") + f"{'Cycliste' if kind == 'cycliste' else 'Pieton'} " + (
            f"{distance:.1f}m" if distance is not None else "N/A")
        _label(image, text, (box[0], box[1] - 2), color, scale=0.5)
        if level == "danger" and (closest is None or distance < closest):
            closest = distance
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (image.shape[1], 30), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
    cyclists = sum((kinds or {}).get(row["track_id"], row["kind"]) == "cycliste" for row in rows)
    cv2.putText(image, f"{sequence_name}  |  image {frame}  |  {time_s:.1f} s  |  pietons : "
                       f"{len(rows) - cyclists}  |  cyclistes : {cyclists}"
                       f"  |  seuil : {threshold:g} m", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    if closest is not None:
        message = f"ALERTE : OBSTACLE PROCHE ({closest:.1f} m)"
        (width, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x, bottom = (image.shape[1] - width) // 2, image.shape[0]
        cv2.rectangle(image, (x - 12, bottom - 46), (x + width + 12, bottom - 8), RED, -1)
        cv2.putText(image, message, (x, bottom - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return image


def render_video(sequence, destination, threshold, progress=None):
    """Write pedestrians.mp4 (H.264, readable in browsers) and summary.json for a threshold."""
    import imageio_ffmpeg

    destination = Path(destination)
    meta = json.loads((destination / "analysis.json").read_text())
    if meta.get("tracker") != TRACKER_VERSION:
        track_detections(sequence, destination)
    rows = load_detections(destination)
    kinds = track_kinds(rows)
    numbers = display_numbers(rows)
    by_frame = {}
    for row in rows:
        by_frame.setdefault(row["frame"], []).append(row)
    frames = meta["frames"]
    first = cv2.imread(str(sequence["folder"] / "image_02" / "data" / sequence["frames"][frames[0]]))
    height, width = first.shape[:2]
    size = (width + width % 2, height + height % 2)  # H.264 needs even dimensions.
    writer = imageio_ffmpeg.write_frames(
        str(destination / "pedestrians.mp4"), size, fps=FPS / meta["step"], codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=7, macro_block_size=1,
        output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for position, frame in enumerate(frames):
            image = cv2.imread(str(sequence["folder"] / "image_02" / "data" / sequence["frames"][frame]))
            image = draw_frame(image, by_frame.get(frame, []), threshold, sequence["name"], frame,
                               frame / FPS, kinds, numbers)
            image = cv2.copyMakeBorder(image, 0, size[1] - height, 0, size[0] - width, cv2.BORDER_CONSTANT)
            writer.send(np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if progress:
                progress(position + 1, len(frames))
    finally:
        writer.close()

    levels = [alert_level(row, threshold) for row in rows]
    seen = {}
    for row in rows:
        seen[row["track_id"]] = max(seen.get(row["track_id"], 0), row["track_hits"])
    confirmed = {track_id for track_id, hits in seen.items() if hits >= CONFIRMED}
    distances = [row["distance_m"] for row in rows if row["distance_m"] is not None]
    alert_frames = sorted({row["frame"] for row, level in zip(rows, levels) if level == "danger"})
    summary = {
        "sequence": sequence["name"],
        "threshold_m": threshold,
        "frames": len(frames),
        "duration_s": round(len(frames) * meta["step"] / FPS, 1),
        "pedestrians": sum(kinds[track_id] == "pieton" for track_id in confirmed),
        "cyclists": sum(kinds[track_id] == "cycliste" for track_id in confirmed),
        "detections": len(rows),
        "pedestrians_in_danger": len({row["track_id"] for row, level in zip(rows, levels)
                                      if level == "danger" and row["track_id"] in confirmed}),
        "alert_frames": len(alert_frames),
        "first_alert_s": round(alert_frames[0] / FPS, 1) if alert_frames else None,
        "min_distance_m": min(distances) if distances else None,
        "analysis_s": meta["analysis_s"],
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
