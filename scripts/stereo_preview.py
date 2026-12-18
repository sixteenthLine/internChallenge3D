"""Reconstruct a rectified Middlebury 2014 pair and export a textured depth grid."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def reconstruct(source, output, width=720):
    calibration = dict(line.split("=", 1) for line in (source / "calib.txt").read_text().splitlines())
    matrix = np.fromstring(calibration["cam0"].strip("[]").replace(";", " "), sep=" ").reshape(3, 3)
    scale = width / int(calibration["width"])
    height = round(int(calibration["height"]) * scale)
    size = (width, height)
    left, right = [cv2.resize(cv2.imread(str(source / f"im{i}.png")), size,
                              interpolation=cv2.INTER_AREA) for i in (0, 1)]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
    disparities = int(np.ceil(float(calibration["ndisp"]) * scale / 16)) * 16

    def match(a, b, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=disparities,
                                        blockSize=5, P1=8 * 25, P2=32 * 25,
                                        uniquenessRatio=7, speckleWindowSize=60, speckleRange=2)
        return matcher.compute(a, b).astype(np.float32) / 16

    forward = match(*gray, 0)
    reverse = match(gray[1], gray[0], -disparities)
    y, x = np.indices(forward.shape)
    xr = np.rint(x - forward).astype(int)
    reverse_at = reverse[y, xr.clip(0, width - 1)]
    valid = forward > 0
    consistent = valid & (xr >= 0) & (xr < width) & (reverse_at >= -disparities) & (np.abs(forward + reverse_at) <= 1)
    # Millimetres. Account for the offset between the two principal points.
    depth = np.zeros(size[::-1], np.uint16)
    z = matrix[0, 0] * scale * float(calibration["baseline"]) / (forward[consistent] + float(calibration["doffs"]) * scale)
    if np.max(z) >= 65535:
        raise ValueError("Depth exceeds the export's 16-bit millimetre range")
    depth[consistent] = np.rint(z).astype(np.uint16)
    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output / "source.webp"), left, [cv2.IMWRITE_WEBP_QUALITY, 88])
    # Store high and low bytes in the red and green channels of a lossless PNG.
    packed = np.zeros((*depth.shape, 3), np.uint8)
    packed[:, :, 2] = depth >> 8
    packed[:, :, 1] = depth & 255
    cv2.imwrite(str(output / "depth.png"), packed)
    info = dict(width=width, height=height, fx=matrix[0, 0] * scale, fy=matrix[1, 1] * height / int(calibration["height"]),
                cx=matrix[0, 2] * scale, cy=matrix[1, 2] * height / int(calibration["height"]),
                median_m=float(np.median(z) / 1000), valid_pixels=int(consistent.sum()))
    (output / "camera.json").write_text(json.dumps(info, indent=2) + "\n")

    truth_file = source / "disp0.pfm"
    if truth_file.exists():
        # Middlebury stores pixel disparities directly in the PFM payload.
        with truth_file.open("rb") as stream:
            if stream.readline().strip() != b"Pf":
                raise ValueError("Expected a grayscale PFM disparity map")
            w, h = map(int, stream.readline().split())
            endian = "<f4" if float(stream.readline()) < 0 else ">f4"
            data = np.fromfile(stream, endian).reshape(h, w)[::-1]
        truth = cv2.resize(data, size, interpolation=cv2.INTER_NEAREST) * scale
        for label, mask in [("SGBM", valid), ("Consistency filter", consistent)]:
            observed = mask & np.isfinite(truth)
            bad = np.abs(forward[observed] - truth[observed]) > 1
            print(f"{label}: {bad.mean():.2%} above 1 px, {observed.sum() / np.isfinite(truth).sum():.2%} coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct(args.source, args.output)
