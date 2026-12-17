"""Train, evaluate and run the KITTI stereo and recognition pipeline on CPU."""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.depth_estimation import load_projections, triangulate
from src.evaluation import evaluate_depth
from src.recognition import ForegroundCNN, SIZE, image_tensor
from src.stereo_matching import compute_sgbm

ROOT = Path(__file__).resolve().parent
KITTI = ROOT / "data" / "KITTI"
MODEL = ROOT / "models" / "kitti_foreground.pt"
OUT = ROOT / "outputs" / "detections"
KITTI_RAW = ROOT / "data" / "KITTI_raw"
DETECTOR_CACHE = ROOT / "models" / "torchvision"
VIDEOS = ROOT / "outputs" / "videos"


def read_image(path, flags=cv2.IMREAD_COLOR):
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def scene_tensor(scene):
    folder = KITTI / "training"
    name = f"{scene}_10.png"
    image = image_tensor(read_image(folder / "image_2" / name))
    labels = read_image(folder / "obj_map" / name, cv2.IMREAD_UNCHANGED)
    mask = cv2.resize((labels > 0).astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    return image, torch.from_numpy(mask[None])


def batches(scenes, shuffle=False):
    images, masks = zip(*(scene_tensor(scene) for scene in scenes))
    return DataLoader(TensorDataset(torch.stack(images), torch.stack(masks)), batch_size=8, shuffle=shuffle)


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    tp = fp = fn = 0
    for images, masks in loader:
        predicted = model(images) >= 0
        target = masks.bool()
        tp += int((predicted & target).sum())
        fp += int((predicted & ~target).sum())
        fn += int((~predicted & target).sum())
    return {"iou": tp / max(1, tp + fp + fn), "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn)}


def train(epochs):
    torch.manual_seed(23)
    scenes = sorted(path.stem.removesuffix("_10")
                    for path in (KITTI / "training" / "obj_map").glob("*_10.png"))
    if len(scenes) < 10:
        raise ValueError("KITTI training/obj_map must contain at least 10 annotated scenes.")
    random.Random(23).shuffle(scenes)
    count = len(scenes) // 5
    validation, test, training = scenes[:count], scenes[count:2 * count], scenes[2 * count:]
    train_loader = batches(training, shuffle=True)
    val_loader = batches(validation)
    model = ForegroundCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best_iou = -1.0
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, masks in train_loader:
            logits = model(images)
            target = masks.float()
            probabilities = logits.sigmoid()
            dice_loss = 1 - (2 * (probabilities * target).sum() + 1) / (
                probabilities.sum() + target.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)
        metrics = evaluate(model, val_loader)
        history.append({"epoch": epoch, "loss": loss_sum / len(training), **metrics})
        print(history[-1], flush=True)
        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL)

    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    report = {"train": training, "validation": validation, "test": test,
              "best_epoch": best_epoch, "history": history,
              "test_metrics": evaluate(model, batches(test))}
    (OUT / "training_report.json").write_text(json.dumps(report, indent=2))
    print("Held-out test:", report["test_metrics"], flush=True)
    print("Held-out scenes:", ", ".join(test), flush=True)


@torch.inference_mode()
def predict(scene, split, destination=None):
    folder = KITTI / split
    name = f"{scene}_10.png"
    image = read_image(folder / "image_2" / name)
    right = read_image(folder / "image_3" / name)
    disparity = compute_sgbm(image, right)
    cameras = load_projections(folder / "calib_cam_to_cam" / f"{scene}.txt")
    depth, distance = triangulate(disparity, *cameras)

    model = ForegroundCNN().eval()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    logits = model(image_tensor(image)[None])
    mask = F.interpolate(logits, image.shape[:2], mode="bilinear", align_corners=False)
    mask = (mask[0, 0].numpy() >= 0).astype(np.uint8)
    count, groups, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    destination = destination or OUT / f"{split}_{scene}"
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "disparity.npy", disparity)
    np.save(destination / "depth_m.npy", depth)
    rows = []
    marked = image.copy()
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area < 150:
            continue
        region = groups == index
        valid = region & np.isfinite(depth)
        coverage = int(valid.sum()) / area
        reliable = valid.sum() >= 30 and coverage >= 0.2
        depth_m = round(float(np.median(depth[valid])), 2) if reliable else None
        distance_m = round(float(np.median(distance[valid])), 2) if reliable else None
        rows.append((index, x, y, width, height, area, round(coverage, 3), depth_m, distance_m))
        cv2.rectangle(marked, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2)
        label = f"#{index} {distance_m:.1f} m" if reliable else f"#{index} N/A"
        cv2.putText(marked, label, (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    with (destination / "objects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("object_id", "x", "y", "width", "height", "mask_pixels",
                         "valid_depth_fraction", "median_depth_m", "median_distance_m"))
        writer.writerows(rows)
    cv2.imwrite(str(destination / "foreground.png"), mask * 255)
    cv2.imwrite(str(destination / "annotated.png"), marked)
    print(f"{len(rows)} regions, {sum(row[-1] is not None for row in rows)} with distance: {destination}")


def video(names, threshold, step, max_frames, reanalyse):
    """Pedestrian detection with stereo distance and alerts on one or several KITTI raw sequences."""
    from src.pedestrian_video import (PedestrianDetector, analyse_sequence, find_sequences, missing_parts,
                                      needs_analysis)
    from src.pedestrian_video import render_video

    for problem in missing_parts(KITTI_RAW):
        print("Attention :", problem)
    sequences = {sequence["name"]: sequence for sequence in find_sequences(KITTI_RAW)}
    if not sequences:
        raise SystemExit(f"Aucune séquence complète dans {KITTI_RAW}.")
    if not names:
        print("Séquences disponibles :", ", ".join(sequences))
        raise SystemExit("Indiquez une séquence ou --all.")
    unknown = [name for name in names if name not in sequences]
    if unknown:
        raise SystemExit(f"Séquence(s) introuvable(s) : {', '.join(unknown)}. "
                         f"Disponibles : {', '.join(sequences)}")
    detector = None
    for name in names:
        destination = VIDEOS / name
        if reanalyse or needs_analysis(destination, step):
            detector = detector or PedestrianDetector(DETECTOR_CACHE)
            print(f"Analyse de {name} ({len(sequences[name]['frames'][::step][:max_frames])} images)...",
                  flush=True)
            analyse_sequence(sequences[name], detector, destination, step, max_frames,
                             progress=lambda done, total: print(f"\r  {done}/{total}", end="", flush=True))
            print()
        summary = render_video(sequences[name], destination, threshold)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(f"Vidéo : {destination / 'pedestrians.mp4'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, default=20, choices=range(1, 101), metavar="1-100")
    commands.add_parser("evaluate-depth")
    inference = commands.add_parser("predict")
    inference.add_argument("scene", type=int, choices=range(200), metavar="0-199")
    inference.add_argument("--split", choices=("training", "testing"), default="testing")
    clip = commands.add_parser("video", help="Piétons, distances et alertes sur des séquences KITTI raw")
    clip.add_argument("sequences", nargs="*", help="ex. 2011_09_28_drive_0016_sync")
    clip.add_argument("--all", action="store_true", help="traiter toutes les séquences de data/KITTI_raw")
    clip.add_argument("--threshold", type=float, default=10.0, help="seuil d'alerte en mètres (défaut 10)")
    clip.add_argument("--step", type=int, default=1, help="traiter une image sur N (défaut 1)")
    clip.add_argument("--max-frames", type=int, default=None, help="nombre maximal d'images")
    clip.add_argument("--reanalyse", action="store_true", help="refaire la détection même si elle existe")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    if args.command == "train":
        train(args.epochs)
    elif args.command == "evaluate-depth":
        report = json.loads((OUT / "training_report.json").read_text())
        metrics = evaluate_depth(KITTI / "training", report["test"], read_image)
        (OUT / "depth_report.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)
    elif args.command == "video":
        from src.pedestrian_video import find_sequences

        names = [sequence["name"] for sequence in find_sequences(KITTI_RAW)] if args.all else args.sequences
        video(names, args.threshold, max(1, args.step), args.max_frames, args.reanalyse)
    else:
        predict(f"{args.scene:06d}", args.split)

