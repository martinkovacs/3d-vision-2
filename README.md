# 3D reconstruction from photos

Camera calibration and two-view 3D reconstruction with OpenCV and NumPy:
SIFT matching, fundamental matrix (RANSAC / MAGSAC), essential matrix decomposition,
mid-point triangulation and colored PLY output.

A step-by-step explanation of the code (what, why and how, including the math)
is in [EXPLANATION.md](EXPLANATION.md) / [EXPLANATION.pdf](EXPLANATION.pdf).

## Setup

```
pip install -r requirements.txt
```

## Usage

1. Put 10-20 chessboard photos in `images/calibration/` (board with 9 x 6 inner corners).
2. Put photos of one object, taken while walking around it, in `images/<object>/`
   (file names in walking order).
3. Run:

```
python calibrate.py      # -> calibration.npz
python reconstruct.py    # -> output/<object>/cloud_0.ply, cloud_1.ply, ... + visualizations
```

Each visualization opens in a window; press any key to continue.
Set `FOLDER` at the top of `reconstruct.py` to the object's folder (the photos here: `images/santa`, `images/globe`, `images/box`).
Open the `.ply` files in MeshLab or CloudCompare.

Use the same camera settings for all photos: same lens, no zoom, same orientation
(portrait or landscape).

## Rebuilding the PDF

The PDF uses the Obsidian-like stylesheet in `docs/style.css` (needs pandoc and WeasyPrint):

```
pandoc EXPLANATION.md -f gfm -s --embed-resources --css docs/style.css --metadata pagetitle="3D Reconstruction" -o explanation.html
weasyprint explanation.html EXPLANATION.pdf
```
