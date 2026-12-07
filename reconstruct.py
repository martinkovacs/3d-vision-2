# Two-view 3D reconstruction.
# Run: python reconstruct.py   ->  one colored point cloud (.ply) per image pair
#
# For each pair of neighboring images (1-2, 2-3, ...):
#   undistort -> SIFT features -> match -> fundamental matrix F
#   -> essential matrix E -> camera pose (R, t) -> mid-point triangulation -> PLY

import glob
import os
import cv2
import numpy as np

FOLDER = "images/santa"                    # photos of one object, in order (sorted by file name)
OUT = "output/" + os.path.basename(FOLDER)  # results go to output/<object name>
WIDTH = 1000                               # must be the same as in calibrate.py


def load(path):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, int(h * WIDTH / w)))


def show(name, img):
    cv2.imwrite(f"{OUT}/{name}.jpg", img)
    cv2.imshow(name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def triangulate(pixels1, pixels2, K, R, t):
    """Mid-point method: shoot a ray from each camera through its pixel,
    find where the two rays come closest, and return the middle point.

    pixels1, pixels2: matching pixel positions in image 1 and image 2
    K: camera matrix from calibration (focal length + image center)
    R: rotation of camera 2 compared to camera 1
    t: direction camera 2 moved compared to camera 1 (length 1)
    """
    K_inv = np.linalg.inv(K)   # turns a pixel into a direction
    center2 = -R.T @ t         # camera 2 position (camera 1 is at 0,0,0)
    points, in_front = [], []
    for (x1, y1), (x2, y2) in zip(pixels1, pixels2):
        ray1 = K_inv @ [x1, y1, 1]          # pixel -> direction from camera 1
        ray2 = R.T @ K_inv @ [x2, y2, 1]    # pixel -> direction from camera 2

        # We want  s * ray1 = center2 + u * ray2   (3 equations, 2 unknowns).
        # The rays don't meet exactly, so least squares finds the closest s, u.
        A = np.column_stack([ray1, -ray2])   # the two rays as columns
        s, u = np.linalg.lstsq(A, center2, rcond=None)[0]

        closest1 = s * ray1              # closest point on ray 1
        closest2 = center2 + u * ray2    # closest point on ray 2
        points.append((closest1 + closest2) / 2)
        in_front.append(s > 0 and u > 0)
    return np.array(points), np.array(in_front)


def save_ply(path, points, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (b, g, r) in zip(points, colors):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")


os.makedirs(OUT, exist_ok=True)
calibration = np.load("calibration.npz")
K, dist = calibration["K"], calibration["dist"]
paths = sorted(glob.glob(FOLDER + "/*"))

for i in range(len(paths) - 1):
    print("\nPair", paths[i], paths[i + 1])

    # ---------- 1. Undistort ----------
    img1 = cv2.undistort(load(paths[i]), K, dist)
    img2 = cv2.undistort(load(paths[i + 1]), K, dist)

    # ---------- 2. Features and matching ----------
    # SIFT finds distinctive points and describes each one.
    sift = cv2.SIFT_create()
    kp1, desc1 = sift.detectAndCompute(img1, None)
    kp2, desc2 = sift.detectAndCompute(img2, None)
    show(f"{i}_keypoints", cv2.drawKeypoints(img1, kp1, None))

    # For every point keep the closest descriptor in the other image,
    # but only if it is clearly better than the 2nd closest (ratio test).
    matches = cv2.BFMatcher().knnMatch(desc1, desc2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print("matches:", len(good))
    # Draw every n-th match (about 100), so they are spread over the whole image.
    some = good[::max(1, len(good) // 100)]
    show(f"{i}_matches", cv2.drawMatches(img1, kp1, img2, kp2, some, None,
                                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS))

    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])

    # ---------- 3. Fundamental matrix ----------
    # RANSAC finds F and tells which matches are wrong. USAC_MAGSAC is an
    # improved RANSAC that also handles scenes where most points lie on one
    # plane (here: the floor), where plain RANSAC often picks a wrong F.
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC)
    correct = mask.ravel() == 1
    p1, p2 = p1[correct], p2[correct]
    print("correct matches:", len(p1))

    # Epipolar lines: a point in image 1 must lie on a line in image 2.
    # Use every n-th match (about 20), so the lines are spread over the image.
    step = max(1, len(p1) // 20)
    lines = cv2.computeCorrespondEpilines(p1[::step], 1, F).reshape(-1, 3)
    vis = img2.copy()
    for (a, b, c), (x, y) in zip(lines, p2[::step]):
        y_left = int(-c / b)                    # line a*x + b*y + c = 0 at x = 0
        y_right = int(-(c + a * WIDTH) / b)     # ... and at x = WIDTH
        cv2.line(vis, (0, y_left), (WIDTH, y_right), (0, 255, 0), 1)
        cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
    show(f"{i}_epipolar_lines", vis)

    # ---------- 4. Essential matrix ----------
    # Same as F, but with the camera's K removed.
    E = K.T @ F @ K

    # ---------- 5. Camera pose + triangulation ----------
    # E gives 4 possible poses. The correct one puts the most points
    # in front of both cameras.
    R1, R2, t = cv2.decomposeEssentialMat(E)
    t = t.ravel()
    options = [(R1, t), (R1, -t), (R2, t), (R2, -t)]
    counts = [triangulate(p1, p2, K, R, t)[1].sum() for R, t in options]
    R, t = options[np.argmax(counts)]
    points, in_front = triangulate(p1, p2, K, R, t)

    # ---------- 6. Filter, visualize, save ----------
    # Keep points in front of the cameras and not too far away (outliers).
    distance = np.linalg.norm(points, axis=1)
    keep = in_front & (distance < 3 * np.median(distance))
    points, p1 = points[keep], p1[keep]
    print("3D points:", len(points))

    # Points on image 1, colored by depth: blue = near, red = far.
    depth = points[:, 2]
    vis = img1.copy()
    for (x, y), z in zip(p1, depth):
        v = int(255 * (z - depth.min()) / (depth.max() - depth.min()))
        cv2.circle(vis, (int(x), int(y)), 4, (255 - v, 0, v), -1)
    show(f"{i}_depth", vis)

    # Color each point with its pixel from image 1 and save.
    colors = [img1[int(y), int(x)] for x, y in p1]
    save_ply(f"{OUT}/cloud_{i}.ply", points, colors)
