# Video to 3D Reconstruction

Move through a real room captured on camera, or inspect a stereo reconstruction of a motorcycle and a chair. The Poster room uses a trained Nerfstudio Gaussian scene. The two stereo examples run on a CPU and recover depth from pairs of photographs.

## Train from video

Open [video_to_3D.ipynb](https://colab.research.google.com/github/sixteenthLine/internChallenge3D/blob/main/video_to_3D.ipynb) in a Colab GPU runtime. Leave `VIDEO_PATH` empty to use Nerfstudio’s [Poster capture](https://huggingface.co/datasets/nerfstudioteam/datasets/tree/main/poster), or set it to an uploaded video of a static scene. Walk around the subject slowly so nearby frames overlap.

1. For a video, the notebook samples up to about 240 frames and runs COLMAP sequential matching to estimate camera poses. Check the reported fraction of registered frames before interpreting the result. The public sample already has camera poses.
2. Splatfacto trains oriented, coloured Gaussians from those views. The default configuration uses `splatfacto-big` for 15,000 iterations. Each run has its own output directory.
3. The export cell saves `splat.ply` and `clean.ply` side by side. Open either file in [SuperSplat](https://superspl.at/editor). The original keeps all trained attributes.

## Clean an existing export

Install the tools with `python -m pip install -r requirements.txt`.

```sh
python scripts/clean_splat.py splat.ply clean.ply --rejected rejected.ply
```

The filter discards non-finite rows and splats below 2.5% opacity. Among the remaining splats it looks for low-opacity Gaussians that are both unusually large and distant from their neighbours. The scale and distance thresholds come from quantiles of that particular capture. Use `--min-alpha` to adjust the first threshold. The optional rejected file contains the finite splats removed by the filter, so a viewer can switch them back on without moving the camera.

On the archived Poster run, the filter retained **450,563 of 501,205** splats. It removed 39,747 faint splats and 10,895 large, isolated low-opacity splats. The room preview uses this existing 10,000-iteration Splatfacto export. Parts of the room outside the capture path remain soft. The count measures the change in representation, not a held-out image score.

For a lightweight browser copy of either layer, convert the PLY with the same settings. The web preview keeps base colour and quantizes geometry. The full PLY retains the view-dependent colour coefficients.

```sh
npx --yes @playcanvas/splat-transform@3.13.1 clean.ply -H 0 -m --spz-version 3 clean.spz
npx --yes @playcanvas/splat-transform@3.13.1 rejected.ply -H 0 -m --spz-version 3 rejected.spz
```

## Reconstruct the stereo examples

Download `im0.png`, `im1.png` and `calib.txt` from the [Motorcycle](https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Motorcycle-perfect/) or [Adirondack](https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Adirondack-perfect/) capture into a directory named for the scene. Include `disp0.pfm` to evaluate the result.

```sh
python scripts/stereo_preview.py Motorcycle previews/Motorcycle
python scripts/stereo_preview.py Adirondack previews/Adirondack
```

OpenCV estimates disparity in both directions. The estimator accepts mutually consistent matches and fills small gaps only when a coarse match also agrees with fine-scale neighbours. Camera calibration converts disparity to metric depth. Each export contains both colour photographs, one lossless millimetre depth grid per camera and the calibrated intrinsics. The right view uses mutually consistent matches. The viewer omits triangles across large depth jumps, so moving sideways exposes gaps around occluded objects.

At 720 pixels wide, errors are measured against the finite reference disparities, resized to the estimator’s resolution. Bad pixels exceed one pixel of disparity error. Coverage is the share of reference pixels with an estimate. Error rates apply to each method’s own valid pixels.

| Scene | Single-pass SGBM bad pixels / coverage | Two-scale consistency bad pixels / coverage |
| --- | --- | --- |
| Motorcycle | 9.52% / 84.88% | 8.96% / 76.56% |
| Adirondack | 12.28% / 83.17% | 10.65% / 73.94% |

Stereo photographs, calibration and reference disparities are from Daniel Scharstein et al., *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*, GCPR 2014. [Dataset and publication](https://vision.middlebury.edu/stereo/data/scenes2014/).

## Reconstruct an object from a ring of photos

Download and extract [DinoRing and TempleRing](https://vision.middlebury.edu/mview/data/) from the Middlebury multi-view dataset by Seitz et al., CVPR 2006.

```sh
python scripts/multiview_preview.py dinoRing previews/Dino
python scripts/multiview_preview.py templeRing previews/Temple
```

The script thresholds each photograph, closes small gaps from shadows, and projects a voxel grid into the calibrated silhouettes. Voxels outside more than one silhouette are discarded. Marching cubes turns the surviving volume into a closed mesh. The dinosaur uses the 43 silhouettes marked reliable by the dataset authors out of 48 captured photos. The temple uses all 47. The viewer includes twelve original photos per object, displays the mesh under neutral lighting, and allows a full horizontal orbit. A visual hull estimates exterior shape and leaves recessed areas filled when they never appear in silhouette.
