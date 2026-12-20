"""Reconstruct a rectified Middlebury 2014 pair and export a textured depth grid."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def reconstruct(source, output, width=720):
    calibration = dict(line.split("=", 1) for line in (source / "calib.txt").read_text().splitlines())
    def intrinsics(key):
        return np.fromstring(calibration[key].strip("[]").replace(";", " "), sep=" ").reshape(3, 3)

    matrix, right_matrix = intrinsics("cam0"), intrinsics("cam1")
    scale = width / int(calibration["width"])
    height = round(int(calibration["height"]) * scale)
    size = (width, height)
    left, right = [cv2.resize(cv2.imread(str(source / f"im{i}.png")), size,
                              interpolation=cv2.INTER_AREA) for i in (0, 1)]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (left, right)]
    disparities = int(np.ceil(float(calibration["ndisp"]) * scale / 16)) * 16

    def estimate(images, count):
        def match(a, b, minimum):
            matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=count,
                                            blockSize=5, P1=8 * 25, P2=32 * 25,
                                            uniquenessRatio=7, speckleWindowSize=60, speckleRange=2)
            return matcher.compute(a, b).astype(np.float32) / 16

        forward = match(*images, 0)
        reverse = match(images[1], images[0], -count)
        y, x = np.indices(forward.shape)
        xr = np.rint(x - forward).astype(int)
        reverse_at = reverse[y, xr.clip(0, forward.shape[1] - 1)]
        consistent = ((forward > 0) & (xr >= 0) & (xr < forward.shape[1]) &
                      (reverse_at >= -count) & (np.abs(forward + reverse_at) <= 1))
        return forward, consistent, reverse

    forward, consistent, reverse = estimate(gray, disparities)
    baseline = forward.copy()
    # Coarser matching gives textureless surfaces a wider support window.
    # Require reciprocal matches there as well and never overwrite a fine match.
    coarse, supported, _ = estimate([cv2.pyrDown(im) for im in gray], int(np.ceil(disparities / 32)) * 16)
    coarse_up = cv2.resize(coarse * 2, size, interpolation=cv2.INTER_NEAREST)
    fill = ~consistent & cv2.resize(supported.astype("uint8"), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    # Only bridge small holes whose fine-scale neighbours support that depth.
    kernel = (7, 7)
    support = cv2.boxFilter(consistent.astype(np.float32), -1, kernel)
    local = cv2.boxFilter(np.where(consistent, forward, 0), -1, kernel) / np.maximum(support, 1e-6)
    fill &= (support > 0.35) & (np.abs(local - coarse_up) <= 0.85)
    forward[fill] = coarse_up[fill]
    consistent |= fill
    # Millimetres. Account for the offset between the two principal points.
    depth = np.zeros(size[::-1], np.uint16)
    z = matrix[0, 0] * scale * float(calibration["baseline"]) / (forward[consistent] + float(calibration["doffs"]) * scale)
    if np.max(z) >= 65535:
        raise ValueError("Depth exceeds the export's 16-bit millimetre range")
    depth[consistent] = np.rint(z).astype(np.uint16)
    output.mkdir(parents=True, exist_ok=True)
    # Reproject the right view too. Keep mutually consistent estimates and
    # retain its own mesh for inspection from its calibrated camera.
    y, x = np.indices(depth.shape)
    right_disparity = -reverse
    lx = np.rint(x + right_disparity).astype(int)
    reverse_valid = ((right_disparity > 0) & (right_disparity <= disparities) & (lx < width) &
                     (np.abs(baseline[y, lx.clip(0, width - 1)] - right_disparity) <= 1))
    right_depth = np.zeros_like(depth)
    right_depth[reverse_valid] = np.rint(matrix[0, 0] * scale * float(calibration["baseline"]) /
        (right_disparity[reverse_valid] + float(calibration["doffs"]) * scale)).astype(np.uint16)

    # Store high and low depth bytes in the red and green channels of a PNG.
    for image, grid, photo, filename in [(left, depth, "source.webp", "depth.png"),
                                         (right, right_depth, "right.webp", "right-depth.png")]:
        cv2.imwrite(str(output / photo), image, [cv2.IMWRITE_WEBP_QUALITY, 88])
        packed = np.zeros((*grid.shape, 3), np.uint8)
        packed[:, :, 2] = grid >> 8
        packed[:, :, 1] = grid & 255
        cv2.imwrite(str(output / filename), packed)
    scale_y = height / int(calibration["height"])
    info = dict(width=width, height=height, fx=matrix[0, 0] * scale, fy=matrix[1, 1] * scale_y,
                cx=matrix[0, 2] * scale, cy=matrix[1, 2] * scale_y,
                median_m=float(np.median(z) / 1000), valid_pixels=int(consistent.sum()),
                frames=["source.webp", "right.webp"], views=2,
                right=dict(fx=right_matrix[0, 0] * scale, fy=right_matrix[1, 1] * scale_y,
                           cx=right_matrix[0, 2] * scale, cy=right_matrix[1, 2] * scale_y,
                           offset=float(calibration["baseline"]) / 1000))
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
        for label, estimate_map, mask in [("SGBM", baseline, baseline > 0), ("Two-scale consistency", forward, consistent)]:
            observed = mask & np.isfinite(truth)
            bad = np.abs(estimate_map[observed] - truth[observed]) > 1
            print(f"{label}: {bad.mean():.2%} above 1 px, {observed.sum() / np.isfinite(truth).sum():.2%} coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct(args.source, args.output)
