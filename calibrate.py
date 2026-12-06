# Camera calibration from chessboard photos.
# Run: python calibrate.py   ->  writes calibration.npz (K and dist)

import glob
import cv2
import numpy as np

FOLDER = "images/calibration"
CORNERS = (9, 6)   # inner corners of the chessboard (where 4 squares meet)
WIDTH = 1000       # every image is resized to this width (same in reconstruct.py)


def load(path):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, int(h * WIDTH / w)))


# 3D positions of the corners on the flat board (z = 0), row by row:
# (0,0,0), (1,0,0), (2,0,0), ..., (0,1,0), (1,1,0), ...
board = np.float32([[x, y, 0] for y in range(CORNERS[1]) for x in range(CORNERS[0])])

points_3d = []  # board corners, once per image
points_2d = []  # where those corners are in each image

for path in sorted(glob.glob(FOLDER + "/*")):
    img = load(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CORNERS)
    print(path, "found" if found else "NOT found")
    if found:
        points_3d.append(board)
        points_2d.append(corners)
        cv2.drawChessboardCorners(img, CORNERS, corners, found)
        cv2.imshow("corners", img)
        cv2.waitKey(300)

image_size = (gray.shape[1], gray.shape[0])
error, K, dist, _, _ = cv2.calibrateCamera(points_3d, points_2d, image_size, None, None)
print("error (should be below ~1 pixel):", error)
print("K =\n", K)
np.savez("calibration.npz", K=K, dist=dist)

# Show the effect of undistortion on the last image.
undistorted = cv2.undistort(img, K, dist)
cv2.imshow("left: original, right: undistorted", np.hstack([img, undistorted]))
cv2.waitKey(0)
