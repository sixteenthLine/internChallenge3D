"""Filter a Nerfstudio Gaussian PLY while preserving its training attributes."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.special import expit


def clean(source, destination, rejected=None, min_alpha=0.025):
    paths = [p.resolve() for p in (source, destination, rejected) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("Use separate paths for the source, cleaned and rejected files")
    if not 0 <= min_alpha < 1:
        raise ValueError("min-alpha must be in [0, 1)")
    cloud = PlyData.read(source)
    points = cloud["vertex"].data
    xyz = np.column_stack([points[k] for k in ("x", "y", "z")])
    scales = np.column_stack([points[f"scale_{i}"] for i in range(3)])
    finite = np.ones(len(points), dtype=bool)
    for name in points.dtype.names:
        finite &= np.isfinite(points[name])
    alpha = expit(points["opacity"])
    keep = finite & (alpha >= min_alpha)
    indices = np.flatnonzero(keep)
    if len(indices) < 8:
        raise ValueError("Too few finite, visible Gaussians to estimate local density")

    # Large isolated Gaussians are often floating haze. Leave dense surfaces
    # and small isolated details alone, even at the edge of the capture.
    nearest = cKDTree(xyz[indices]).query(xyz[indices], k=[8], workers=-1)[0][:, 0]
    broad = scales[indices].max(axis=1)
    isolated = nearest > np.quantile(nearest, 0.96)
    oversized = broad > np.quantile(broad, 0.94)
    haze = isolated & oversized & (alpha[indices] < 0.35)
    keep[indices[haze]] = False

    def write(path, mask):
        path.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(points[mask], "vertex")], text=False,
                byte_order="<", comments=cloud.comments).write(path)

    write(destination, keep)
    if rejected:
        write(rejected, finite & ~keep)
    return dict(input=len(points), retained=int(keep.sum()), invalid=int((~finite).sum()),
                faint=int((finite & (alpha < min_alpha)).sum()), isolated_haze=int(haze.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--rejected", type=Path, help="Optional layer for same-camera comparisons")
    parser.add_argument("--min-alpha", type=float, default=0.025)
    args = parser.parse_args()
    print(json.dumps(clean(args.source, args.destination, args.rejected, args.min_alpha), indent=2))
