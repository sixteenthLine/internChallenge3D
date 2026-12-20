"""Reconstruct a visual hull from a Middlebury ring capture, then export a web mesh."""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy import ndimage
from skimage.measure import marching_cubes


def capture(source, output, spacing=0.0012):
    rows = next(source.glob("*_par.txt")).read_text().splitlines()[1:]
    angles = {row.split()[2]: float(row.split()[0])
              for row in next(source.glob("*_ang.txt")).read_text().splitlines() if row.strip()}
    bounds = re.findall(r"\((-?\d+\.\d+) (-?\d+\.\d+) (-?\d+\.\d+)\)", (source / "README.txt").read_text())
    low, high = np.array(bounds[:2], dtype=float)
    center = (low + high) / 2
    axes = [np.arange(a - 4 * spacing, b + 4 * spacing, spacing) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    exclusions = np.zeros(len(points), dtype=np.uint8)
    good = next(source.glob("*_good_silhouette_images.txt"), None)
    selected = set(good.read_text().split()) if good else None
    cameras, images = [], []
    silhouettes = 0

    for row in rows:
        name, *values = row.split()
        values = np.array(values, dtype=float)
        k, r, t = values[:9].reshape(3, 3), values[9:18].reshape(3, 3), values[18:]
        image = cv2.imread(str(source / name))
        eye, image_right = -r.T @ t, r[0]
        images.append((name, eye, image_right))
        cameras.append(eye)
        if selected is not None and name not in selected:
            continue
        silhouettes += 1
        # The rigs have a black background. Close internal holes from dark
        # shadows and allow a small tolerance around each silhouette.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = (gray > (46 if selected is not None else 31)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        loops, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outer = np.zeros_like(mask)
        cv2.drawContours(outer, [max(loops, key=cv2.contourArea)], -1, 1, cv2.FILLED)
        if selected is not None:
            mask = outer
        else:
            # Preserve openings between the temple columns. Fill only small
            # dark patches enclosed by the silhouette.
            holes = outer & (1 - mask)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(holes)
            large = stats[:, cv2.CC_STAT_AREA] >= 180
            large[0] = False
            mask = outer & ~large[labels].astype(np.uint8)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        projected = (points @ r.T + t) @ k.T
        x, y = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int).T
        height, width = mask.shape
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        exclusions[inside] += 1 - mask[y[inside], x[inside]]

    # Allow occasional segmentation errors. Discard disconnected fragments
    # before extracting a surface from the smoothed voxel occupancy.
    occupied = (exclusions <= 1).reshape(grid.shape[:3])
    occupied[[0, -1], :, :] = occupied[:, [0, -1], :] = occupied[:, :, [0, -1]] = False
    components, n = ndimage.label(occupied)
    if n == 0:
        raise ValueError(f"No surface reconstructed from {source}")
    volume = ndimage.gaussian_filter((components == np.bincount(components.ravel())[1:].argmax() + 1).astype(np.float32), 1.15)
    vertices, faces, _, _ = marching_cubes(volume, level=.5, spacing=(spacing,) * 3, gradient_direction="ascent")
    vertices += np.array([axis[0] for axis in axes])

    # The ring plane defines vertical even when the calibration axes differ.
    cameras = np.array(cameras)
    vertical = np.linalg.svd(cameras - cameras.mean(axis=0), full_matrices=False)[2][-1]
    normal_up = np.array([right * (1 if angles[name] < 0 else -1) for name, _, right in images]).mean(axis=0)
    if vertical @ normal_up < 0:
        vertical = -vertical
    radial = cameras[0] - center
    forward = radial - (radial @ vertical) * vertical
    forward /= np.linalg.norm(forward)
    basis = np.stack([np.cross(vertical, forward), vertical, forward], axis=1)
    extent = (high - low).max()
    vertices = (vertices - center) @ basis / extent * 2

    output.mkdir(parents=True, exist_ok=True)
    records = np.rec.fromarrays(vertices.T.astype("<f4"), names="x,y,z")
    triangles = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    triangles["vertex_indices"] = faces
    PlyData([PlyElement.describe(records, "vertex"), PlyElement.describe(triangles, "face")]).write(output / "surface.ply")

    frames, eyes = [], []
    step = max(1, round(len(images) / 12))
    sample = images[::step]
    if source.name.lower().startswith("dino"):
        sample = sample[1:] + sample[:1]
    for name, eye, _ in sample:
        frame = cv2.imread(str(source / name))
        upright = cv2.ROTATE_90_COUNTERCLOCKWISE if angles[name] < 0 else cv2.ROTATE_90_CLOCKWISE
        frame = cv2.rotate(frame, upright)
        frame = cv2.resize(frame, (360, 480), interpolation=cv2.INTER_AREA)
        file = f"view-{len(frames) + 1:02d}.webp"
        cv2.imwrite(str(output / file), frame, [cv2.IMWRITE_WEBP_QUALITY, 83])
        frames.append(file)
        direction = (eye - center) @ basis
        eyes.append((direction / np.linalg.norm(direction) * 4.15).round(5).tolist())
    (output / "camera.json").write_text(json.dumps({"frames": frames, "eyes": eyes, "views": len(rows),
                                                     "silhouettes": silhouettes}, indent=2) + "\n")
    print(f"{source.name}: {silhouettes} silhouettes, {len(vertices)} vertices, {len(frames)} source photos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.source, args.output)
