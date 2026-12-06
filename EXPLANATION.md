---
title: "3D Reconstruction from Photos: How the Code Works"
subtitle: "Step-by-step explanation of calibrate.py and reconstruct.py"
geometry: margin=2cm
fontsize: 11pt
toc: true
toc-depth: 2
colorlinks: true
header-includes:
  - \DefineVerbatimEnvironment{Highlighting}{Verbatim}{commandchars=\\\{\},fontsize=\footnotesize}
---

# How to read this document

Every step of the code is explained in the same pattern:

- **What**: what the line or function does.
- **How**: what happens inside, including the math.
- **Why**: why we need this step at all.
- **Why not something simpler?**: the simpler alternative, and why we did not use it.

Part 1 is a short math toolbox: everything used later is explained there once. If a later section uses a word you don't know, look it up in Part 1 or in the glossary at the end.

\newpage

# Part 1: The math toolbox

## 1.1 Vectors, dot product, perpendicular

A 3D vector is three numbers, $v = (x, y, z)$. It can mean a **position** (a point in space) or a **direction** (an arrow).

The **dot product** of two vectors is
$$a \cdot b = a_x b_x + a_y b_y + a_z b_z .$$
The one fact you need: **$a \cdot b = 0$ exactly when $a$ and $b$ are perpendicular.** In NumPy, `a @ b` computes the dot product of two vectors.

The **length** of a vector is $\|v\| = \sqrt{v \cdot v}$. In NumPy: `np.linalg.norm(v)`.

## 1.2 Matrices, `@`, transpose, inverse

A matrix times a vector gives a new vector. In NumPy, `M @ v` means matrix multiplication (not element-wise `*`).

- **Transpose** $M^T$ (`M.T`): rows become columns.
- **Inverse** $M^{-1}$ (`np.linalg.inv(M)`): the matrix that undoes $M$, so $M^{-1} M v = v$.

## 1.3 Rotation matrices

A rotation is a $3 \times 3$ matrix $R$. Two properties are used in the code:

1. **The inverse of a rotation is its transpose:** $R^{-1} = R^T$. Rotating by $R$ and then by $R^T$ brings you back. That's why the code writes `R.T` where you might expect `np.linalg.inv(R)`.
2. **A rotation doesn't change lengths**, and its determinant is $+1$. (A determinant of $-1$ would be a mirror, not a rotation.)

## 1.4 The pinhole camera model and the matrix $K$

A camera turns a 3D point into a pixel. Put the camera at the origin, looking along the $+Z$ axis. A point $X = (X, Y, Z)$ in front of the camera lands at pixel
$$u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .$$

- $f_x, f_y$: **focal length** in pixels (how much the camera "zooms").
- $c_x, c_y$: **principal point**, the pixel where the optical axis hits the image (roughly the image center).
- Dividing by $Z$ is perspective: far things look smaller.

The same thing written with a matrix:
$$
Z \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
= \underbrace{\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}}_{K}
\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}.
$$
**$K$ is the camera matrix** (also called the intrinsic matrix). It describes the camera itself, not where the camera is. Calibration finds it.

**Going backwards: pixel to direction.** Multiply both sides by $K^{-1}$:
$$K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} X/Z \\ Y/Z \\ 1 \end{bmatrix}.$$
This is the **direction** in which the camera saw the point. We don't know how far along this direction the point is (its depth $Z$ is lost), but we know the direction. Notice that its third number is exactly 1. This becomes important in triangulation.

## 1.5 Homogeneous coordinates (the extra "1")

A pixel $(u, v)$ is often written as $(u, v, 1)$. The extra 1 lets us write the shift by $c_x, c_y$ as part of a matrix multiplication (see $K$ above). In the code, `[x1, y1, 1]` is exactly this.

## 1.6 Two cameras: $R$ and $t$

We use camera 1 as the coordinate system of the whole world: camera 1 is at $(0,0,0)$ and looks along $+Z$. Camera 2 is somewhere else and turned differently. A point with coordinates $X_1$ (as seen from camera 1) has coordinates
$$X_2 = R X_1 + t$$
as seen from camera 2.

- $R$: **rotation** of camera 2 compared to camera 1.
- $t$: **translation**, related to how camera 2 moved.

This is the same convention as the practice notebooks ($P = K[I|0]$, $P' = K[R|t]$).

**Where is camera 2?** Camera 2's own center is at $(0,0,0)$ in its own coordinates. So we look for the point $C_2$ (in camera-1 coordinates) with $R C_2 + t = 0$:
$$R C_2 = -t \;\;\Rightarrow\;\; C_2 = -R^{-1} t = -R^T t .$$
This is the code line `center2 = -R.T @ t`.

## 1.7 Least squares

Sometimes there are **more equations than unknowns** and no exact solution. Example: find $x$ with $x = 2$ and $x = 4$. Least squares picks the $x$ that makes the sum of squared errors smallest:
$$(x-2)^2 + (x-4)^2 \;\to\; \text{smallest at } x = 3 .$$
In matrix form: find $x$ that minimizes $\|A x - b\|^2$. The minimum is where the derivative is zero, which gives the **normal equations**:
$$A^T A \, x = A^T b .$$
NumPy's `np.linalg.lstsq(A, b)` solves this problem. Section 3.7 shows what it means for triangulation.

## 1.8 SVD (Singular Value Decomposition)

Any matrix $M$ can be split into three parts:
$$M = U \, \Sigma \, V^T$$
where $U$ and $V$ are rotations (or mirrors) and $\Sigma$ is a diagonal matrix with non-negative numbers, the **singular values**, from largest to smallest. Intuitively: rotate, stretch along the axes, rotate again. The singular values say how much the matrix stretches in each direction, and a singular value of 0 means one direction is squashed flat.

You don't compute SVD by hand. You need to know that it exists and that it is the standard, numerically stable tool for:

- solving $A f = 0$ (the 8-point algorithm for $F$),
- splitting the essential matrix $E$ into $R$ and $t$,
- least squares (`lstsq` uses it internally).

## 1.9 RANSAC

RANSAC (RANdom SAmple Consensus) fits a model to data that contains **wrong data points** (outliers):

1. Pick a **small random set** of data points, just enough to compute the model.
2. Compute the model from them.
3. Count how many of *all* data points agree with this model (are closer than a threshold). These are the **inliers**.
4. Repeat many times. Keep the model with the most inliers.

Why it works: if a random sample happens to contain only correct points, the model is good and many points agree with it. Wrong points disagree with each other, so a model built on them gets little support. The number of tries needed is
$$N = \frac{\log(1 - p)}{\log(1 - w^s)}$$
where $p$ is the desired confidence (e.g. 0.99), $w$ the fraction of correct points and $s$ the sample size. Example: 50% correct points, $s = 8$, $p = 0.99$ gives $N \approx 1177$ tries. That's fast for a computer.

\newpage

# Part 2: `calibrate.py`

**Goal:** find the camera matrix $K$ and the lens distortion of your phone camera, by photographing a chessboard of known shape.

## 2.1 Settings

```python
FOLDER = "images/calibration"
CORNERS = (9, 6)   # inner corners of the chessboard (where 4 squares meet)
WIDTH = 1000       # every image is resized to this width (same in reconstruct.py)
```

- **What:** where the photos are, how many inner corners the board has, and the working image width.
- **Why inner corners:** OpenCV finds the points where four squares meet. A board with $10 \times 7$ squares has $9 \times 6$ inner corners.
- **Why `WIDTH` must be the same in both scripts:** $K$ is measured in pixels. If the image is twice as wide, $f_x$ and $c_x$ are twice as large. A $K$ from 1000-pixel-wide images is only correct for 1000-pixel-wide images.

## 2.2 `load(path)`

```python
def load(path):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    return cv2.resize(img, (WIDTH, int(h * WIDTH / w)))
```

- **What:** reads the image and resizes it to `WIDTH` pixels wide, keeping the aspect ratio.
- **Why resize:** phone photos are about 4000 pixels wide. Chessboard detection and SIFT would be slow on them, and 1000 pixels is plenty for this task.
- **Why not skip it?** Slower, and you'd have to remember never to mix image sizes. Resizing in one function in both scripts guarantees the same size everywhere.
- **Note:** `img.shape` is `(height, width, channels)`. Height comes first because images are stored as rows of pixels.

## 2.3 The 3D board points

```python
board = np.float32([[x, y, 0] for y in range(CORNERS[1]) for x in range(CORNERS[0])])
```

- **What:** the 3D position of every inner corner **on the board itself**: $(0,0,0), (1,0,0), \dots, (8,0,0), (0,1,0), \dots$
- **Why $z = 0$:** the board is flat, so we put it in the $z = 0$ plane. We are free to choose the board's own coordinate system.
- **Why the unit is "one square" and not millimeters:** the square size only changes how far away the board appears to be. It does **not** change $K$. (Twice as big squares twice as far away look identical.) We only need $K$, so the unit doesn't matter.
- **Why this order:** row by row, $x$ changing fastest. This is the same order in which `findChessboardCorners` returns the corners, so point number $i$ in `board` matches corner number $i$ in the image.

## 2.4 Finding the corners

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
found, corners = cv2.findChessboardCorners(gray, CORNERS)
```

- **What:** finds the pixel positions of the inner corners. `found` is `True` if the whole board was found.
- **How:** the image is turned into black and white (thresholding), the black squares are found as four-sided shapes, and their arrangement is checked against the expected grid.
- **Why grayscale:** the detector only needs brightness; color adds nothing.
- **Why a chessboard:** its corners are sharp, easy to find precisely, and we know their exact 3D layout. This "known 3D points + their pixel positions" pair is what makes calibration possible.
- **Why not more precise corners?** OpenCV also offers `cv2.cornerSubPix` to refine the corner positions to a fraction of a pixel. We skipped it to keep the code short. The printed calibration error tells you whether it's needed: below about 1 pixel, the result is good enough for this task.

`cv2.drawChessboardCorners` and `cv2.imshow` show the detected corners (the required visualization). `cv2.waitKey(300)` shows each image for 300 ms.

## 2.5 `calibrateCamera`

```python
error, K, dist, _, _ = cv2.calibrateCamera(points_3d, points_2d, image_size, None, None)
```

- **What:** finds $K$ and the distortion coefficients `dist` from all the (3D board point, 2D pixel) pairs.
- **Inputs:** `points_3d` is a list of board points (the same board for each image), `points_2d` the detected corners in each image, `image_size` the image size. The two `None`s mean "no initial guess for K and dist".
- **Outputs:**
  - `error`: the RMS **reprojection error** in pixels (explained below).
  - `K`: the camera matrix.
  - `dist`: 5 distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$.
  - The two ignored outputs (`_`) are the position and rotation of the board in each photo. We don't need them.

**How (Zhang's method):**

1. For each photo, the flat board and its image are related by a homography (a $3 \times 3$ matrix that maps a plane to a plane). It can be computed from the corners.
2. Each homography gives two equations about $K$. With several photos from different angles, OpenCV solves for a first estimate of $K$.
3. Then a numerical optimization (Levenberg-Marquardt) adjusts $K$, the distortion and all board poses together, to minimize the **reprojection error**: project the 3D board corners into each image with the current estimate, and measure how far they land from the detected corners.

**The distortion model.** Real lenses bend straight lines, especially near the image edges. OpenCV models this as
$$x_d = x\,(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + \text{(tangential terms with } p_1, p_2),$$
where $(x, y)$ is the ideal position, $r$ its distance from the image center and $x_d$ the distorted position. $k_1, k_2, k_3$ are radial distortion ("barrel" or "pincushion"); $p_1, p_2$ handle a lens that's slightly tilted relative to the sensor.

**Why photos from many different angles?** If all photos show the board straight on, a camera with a longer focal length farther away looks the same as a shorter focal length closer up. Tilted views break this ambiguity.

**What a good result looks like:** error below about 1 pixel. $f_x \approx f_y$, and $(c_x, c_y)$ close to the image center.

`np.savez` saves `K` and `dist` to `calibration.npz` so the second script can load them.

## 2.6 Undistortion preview

```python
undistorted = cv2.undistort(img, K, dist)
cv2.imshow("left: original, right: undistorted", np.hstack([img, undistorted]))
```

`cv2.undistort` removes the lens distortion (section 3.2). `np.hstack` puts the two images side by side. This is the visualization of the undistortion step.

\newpage

# Part 3: `reconstruct.py`

**Goal:** from two photos of the same object taken from different positions, compute the 3D positions of points on the object.

**The core idea in one paragraph.** One photo loses depth: a pixel only tells you the *direction* towards the point (section 1.4). With a second photo from a different place you get a second direction. Where the two directions (rays) meet is the 3D point. To do this we need to know (a) which pixel in image 2 shows the same point as a pixel in image 1 (**feature matching**), and (b) where camera 2 is compared to camera 1 (**pose**: $R$ and $t$). We get the pose from the matches themselves, through the fundamental matrix $F$ and the essential matrix $E$.

The script processes neighbouring images as pairs: (1,2), (2,3), and so on. Each pair gives its own point cloud.

## 3.1 Setup and helper functions

```python
calibration = np.load("calibration.npz")
K, dist = calibration["K"], calibration["dist"]
paths = sorted(glob.glob(FOLDER + "/*"))
for i in range(len(paths) - 1):
```

- Loads $K$ and `dist` from the calibration step.
- `glob` lists all files in the folder. `sorted` puts them in file-name order, which should be the order you walked around the object.
- The loop runs over neighbouring pairs, `paths[i]` and `paths[i + 1]`. **Why neighbours:** neighbouring photos are the most similar, so they have the most matching features.

`show(name, img)` saves an image to `output/` and displays it until you press a key. `load` is the same as in `calibrate.py`.

## 3.2 Step 1: Undistort

```python
img1 = cv2.undistort(load(paths[i]), K, dist)
```

- **What:** removes the lens distortion from both images.
- **How:** for each pixel of the output image, OpenCV computes where that pixel came from in the distorted image (using the distortion formula from 2.5) and copies the color from there. The output uses the same $K$, so we keep using $K$ afterwards.
- **Why:** everything that follows ($F$, $E$, triangulation) assumes the **pinhole model**, where straight lines in the world stay straight in the image. Lens distortion breaks this, especially near the edges, and the geometry would be slightly wrong.
- **Why not skip it?** Modern phones already correct most distortion, so skipping it often works. But the task requires the step, and it costs one line.

## 3.3 Step 2: Features (SIFT)

```python
sift = cv2.SIFT_create()
kp1, desc1 = sift.detectAndCompute(img1, None)
```

- **What:** finds **keypoints** (distinctive spots such as corners and blobs) and computes a **descriptor** for each one: 128 numbers that describe what the area around the point looks like, like a fingerprint.
- **Outputs:** `kp1` is a list of keypoints (each has a position `.pt`, a size and an orientation). `desc1` is an $N \times 128$ array, one row per keypoint.
- **`None`:** means "no mask", search the whole image. (A mask would restrict the search to part of the image.)
- **How SIFT finds keypoints:** it blurs the image more and more and subtracts neighbouring blur levels (Difference of Gaussians). Blobs show up as strong peaks, at the blur level that matches their size. That's why SIFT finds the same spot whether it's near (big) or far (small): it is **scale invariant**.
- **How SIFT describes a keypoint:** it takes the area around the point, turns it so the dominant gradient direction points "up" (this makes it **rotation invariant**), splits it into a $4 \times 4$ grid, and in each cell counts gradient directions in 8 bins. $4 \times 4 \times 8 = 128$ numbers.
- **Why SIFT:** when you walk around an object, the same spot appears at a different size and angle in each photo. SIFT handles this well and is one of the most reliable classic detectors.
- **Why not ORB (simpler and faster)?** ORB is binary and much faster, but less accurate and less robust to changes in viewpoint and scale. We only process a few images, so speed doesn't matter, but accuracy does: every wrong match makes the geometry worse.
- SIFT works on brightness only. When you pass a color image, OpenCV converts it to grayscale internally.

`cv2.drawKeypoints` draws the keypoints (the visualization of feature detection).

## 3.4 Step 2: Matching and the ratio test

```python
matches = cv2.BFMatcher().knnMatch(desc1, desc2, k=2)
good = [m for m, n in matches if m.distance < 0.75 * n.distance]
```

- **What:** for each descriptor in image 1, find the most similar descriptor in image 2, and keep only the reliable matches.
- **How `BFMatcher`:** "brute force". It compares each descriptor in image 1 to **every** descriptor in image 2 using the Euclidean distance (the length of the difference of the two 128-number vectors). Small distance means they look similar.
- **`knnMatch(..., k=2)`:** returns the **2 best** candidates for each point: `m` (best) and `n` (second best).
- **The ratio test (David Lowe, the inventor of SIFT):** keep the match only if the best is clearly better than the second best: `m.distance < 0.75 * n.distance`.
- **Why the ratio test:** with repeated patterns (two similar windows, a regular texture) a point has several look-alikes. If the best and second-best candidates are almost equally good, we can't tell which is right, so we throw the match away. A match whose best candidate is much better than everything else is very likely correct.
- **Why not just take the best match (simpler)?** Then every point gets a match, including points that aren't even visible in image 2. You'd get many wrong matches. RANSAC (next step) can remove some, but the fewer wrong matches go in, the more reliable it is.
- **Why 0.75:** a common value. Lowe suggested 0.8. Lower values mean fewer but more reliable matches.
- **Why brute force and not FLANN (faster approximate matching)?** With a few thousand points, brute force takes well under a second and is exact.

```python
p1 = np.float32([kp1[m.queryIdx].pt for m in good])
p2 = np.float32([kp2[m.trainIdx].pt for m in good])
```

Each match stores two indices: `queryIdx` is the keypoint's number in image 1, `trainIdx` its partner's number in image 2. These lines turn the matches into two arrays of pixel positions, where row $i$ of `p1` and row $i$ of `p2` show the same 3D point.

`cv2.drawMatches` draws the matches between the two images (`good[:100]`: only the first 100, so the picture stays readable).

## 3.5 Step 3: The fundamental matrix $F$

```python
F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC)
correct = mask.ravel() == 1
p1, p2 = p1[correct], p2[correct]
```

### What $F$ is: epipolar geometry

Take a 3D point $X$ and the two camera centers $C_1, C_2$. These three points form a plane, the **epipolar plane**. A pixel $x_1$ in image 1 tells us that $X$ is somewhere on the ray from $C_1$ through $x_1$. Seen from camera 2, that whole ray appears as a **line** in image 2: the **epipolar line**. So the matching pixel $x_2$ must lie on that line.

The fundamental matrix expresses exactly this. For every correct match (in homogeneous pixel coordinates):
$$x_2^T \, F \, x_1 = 0 .$$
$F x_1$ is a vector $(a, b, c)$ describing the epipolar line $a u + b v + c = 0$ in image 2. "$x_2$ lies on that line" means $x_2^T (F x_1) = 0$.

Facts about $F$:

- $3 \times 3$, but **only defined up to scale** ($2F$ gives the same lines), and it has **rank 2** (one singular value is 0). That leaves 7 degrees of freedom.
- It works with **pixels** and doesn't need $K$. It contains both the cameras' internals and their relative pose: $F = K^{-T} [t]_\times R \, K^{-1}$ (derived in the epipolar notebook).

### How it's computed: the 8-point algorithm

Writing out $x_2^T F x_1 = 0$ for one match gives one **linear** equation in the 9 entries of $F$:
$$u_2 u_1 f_{11} + u_2 v_1 f_{12} + u_2 f_{13} + v_2 u_1 f_{21} + v_2 v_1 f_{22} + v_2 f_{23} + u_1 f_{31} + v_1 f_{32} + f_{33} = 0 .$$
Stack 8 or more matches and you get $A f = 0$. Its solution (with $\|f\| = 1$, to avoid $f = 0$) is the last right-singular vector of $A$ (SVD). Afterwards the smallest singular value of $F$ is set to 0 to make it rank 2. The points are normalized first (Hartley normalization) for numerical stability. This is exactly what the epipolar practice notebook implements by hand.

### What `FM_RANSAC` adds

`cv2.FM_RANSAC` wraps this in RANSAC (section 1.9): it computes $F$ from many random small samples of matches and keeps the $F$ that the most matches agree with. "Agree" means the point is within a threshold distance from its epipolar line (default: 3 pixels, with 99% confidence).

- **`mask`:** one value per match: 1 if RANSAC considered it correct (inlier), 0 if wrong (outlier).
- **`mask.ravel() == 1`:** `mask` comes as an $N \times 1$ column. `.ravel()` flattens it to a plain list of $N$ numbers, and `== 1` turns it into True/False.
- **`p1[correct]`:** NumPy boolean indexing, which keeps only the rows where `correct` is True.

### Why

We need $F$ to get $E$, and $E$ to get the camera pose. RANSAC also gives us a clean set of correct matches for triangulation: a wrong match would create a 3D point in a random place.

### Why not something simpler?

- **The plain 8-point algorithm on all matches (`cv2.FM_8POINT`)?** It fits $F$ by least squares to *all* matches. Least squares tries to satisfy every equation a little, so a single badly wrong match can pull the solution far off. After the ratio test, typically 10-30% of matches are still wrong. That's far too many for plain least squares. RANSAC ignores them instead of averaging them in.
- **Estimating $E$ directly with `cv2.findEssentialMat` (the 5-point algorithm)?** Since we know $K$, this is actually the more stable method, because it uses the fact that the camera is calibrated. But the task explicitly asks for the fundamental matrix, so we compute $F$ and convert it.

### Epipolar line visualization

```python
lines = cv2.computeCorrespondEpilines(p1[:20], 1, F).reshape(-1, 3)
for (a, b, c), (x, y) in zip(lines, p2[:20]):
    y_left = int(-c / b)                    # line a*x + b*y + c = 0 at x = 0
    y_right = int(-(c + a * WIDTH) / b)     # ... and at x = WIDTH
```

- **What:** for the first 20 points of image 1, computes their epipolar lines in image 2 and draws them, together with the matching points.
- **`computeCorrespondEpilines(points, 1, F)`:** computes $F x_1$ for each point. The `1` says the points come from image 1. OpenCV scales each line so that $a^2 + b^2 = 1$.
- **`.reshape(-1, 3)`:** OpenCV returns a 3D array of shape $N \times 1 \times 3$. This turns it into $N$ rows of $(a, b, c)$. `-1` means "figure out this size yourself".
- **Drawing the line:** a line $a x + b y + c = 0$ is drawn between its points at the left edge ($x = 0 \Rightarrow y = -c/b$) and the right edge ($x = W \Rightarrow y = -(c + aW)/b$).
- **Why:** this is the proof that $F$ is right. Each red dot (the real match) should lie on its green line. If the dots are far from their lines, $F$ is wrong.
- **Limitation:** a perfectly vertical line has $b = 0$ and would divide by zero. With a camera moving around an object the lines are mostly horizontal, so this practically never happens.

## 3.6 Step 4: The essential matrix $E$

```python
E = K.T @ F @ K
```

- **What:** converts the fundamental matrix into the essential matrix.
- **Why:** $F$ mixes two things, the camera's internals ($K$) and the motion between the cameras ($R, t$). $E$ is the same relation **without $K$**: it only contains the motion, $E = [t]_\times R$. That's why $E$ can be split into $R$ and $t$ (next step), while $F$ can't directly.

**How (derivation).** From section 1.4, a pixel $x$ corresponds to the direction $q = K^{-1} x$, so $x = K q$. The essential matrix is the epipolar constraint written for directions instead of pixels:
$$q_2^T E \, q_1 = 0 .$$
Substitute $q = K^{-1}x$:
$$(K^{-1} x_2)^T E \, (K^{-1} x_1) = x_2^T \underbrace{K^{-T} E \, K^{-1}}_{F} \, x_1 = 0 .$$
So $F = K^{-T} E K^{-1}$. Multiply by $K^T$ on the left and $K$ on the right:
$$E = K^T F K .$$

- **Why the same $K$ on both sides:** both photos were taken with the same camera at the same settings. With two different cameras it would be $E = K_2^T F K_1$.
- **The singular values:** a perfect $E$ has singular values $(\sigma, \sigma, 0)$. Our $E$ from a noisy $F$ only approximately does. The practice notebook explicitly forces this pattern. We don't need to, because `decomposeEssentialMat` only uses the $U$ and $V$ parts of the SVD and ignores the singular values, which is the same as forcing them.

## 3.7 Step 5: Camera pose from $E$

```python
R1, R2, t = cv2.decomposeEssentialMat(E)
t = t.ravel()
options = [(R1, t), (R1, -t), (R2, t), (R2, -t)]
counts = [triangulate(p1, p2, K, R, t)[1].sum() for R, t in options]
R, t = options[np.argmax(counts)]
points, in_front = triangulate(p1, p2, K, R, t)
```

### What `decomposeEssentialMat` does

It splits $E$ into two possible rotations and one translation direction:
$$E = U \operatorname{diag}(1, 1, 0) V^T, \qquad
W = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix},$$
$$R_1 = U W V^T, \qquad R_2 = U W^T V^T, \qquad t = \pm\,(\text{third column of } U).$$
(Signs are fixed so that $\det R = +1$, a real rotation.) This is the same math as `decompose_essential` in the triangulation practice notebook.

### Why there are 4 options

- **Two signs of $t$:** the epipolar constraint $q_2^T E q_1 = 0$ is also satisfied by $-E$, so $E$ can't tell whether camera 2 moved left or right.
- **Two rotations:** $R_1$ and $R_2$ differ by a 180° turn around the line connecting the cameras.

All 4 combinations explain the matches equally well, but in 3 of them the points end up **behind** one or both cameras, which is physically impossible.

### How the right one is chosen (cheirality check)

For each of the 4 options we triangulate all points and count how many are in front of both cameras. The correct option has (almost) all points in front.

- **`triangulate(...)[1]`:** `triangulate` returns two things, `(points, in_front)`. `[1]` takes the second one, the True/False list.
- **`.sum()`:** True counts as 1 and False as 0, so the sum is the number of points in front.
- **`np.argmax(counts)`:** the **position** of the largest number in the list (0, 1, 2 or 3), i.e. which option won.
- **Then triangulate once more** with the winner to get the final points.

### Details

- **`t.ravel()`:** OpenCV returns $t$ as a $3 \times 1$ column. `.ravel()` makes it a plain vector of 3 numbers so it works with the rest of the code.
- **$t$ has length 1. Why?** From images alone, **the overall scale cannot be determined**: a scene twice as big, photographed from twice as far apart, gives exactly the same images. So $t$ only gives the direction of the motion, and the point cloud's units are "distance between the two cameras".

### Why not something simpler?

- **Why count all points instead of checking just one?** A single point could be a wrong match that survived RANSAC, or very noisy. A majority vote over hundreds of points is robust.
- **Why not `cv2.recoverPose`, which does all of this in one call?** It would hide the decomposition and the cheirality check, and it uses OpenCV's own (linear) triangulation inside. The task asks for the decomposition of $E$ and the mid-point method, so we choose the pose with our own triangulation.
- **Why triangulate 5 times instead of 4?** Simpler code. The extra run takes a fraction of a second.

## 3.8 Mid-point triangulation: `triangulate()`

```python
def triangulate(pixels1, pixels2, K, R, t):
    K_inv = np.linalg.inv(K)   # turns a pixel into a direction
    center2 = -R.T @ t         # camera 2 position (camera 1 is at 0,0,0)
    points, in_front = [], []
    for (x1, y1), (x2, y2) in zip(pixels1, pixels2):
        ray1 = K_inv @ [x1, y1, 1]          # pixel -> direction from camera 1
        ray2 = R.T @ K_inv @ [x2, y2, 1]    # pixel -> direction from camera 2
        A = np.column_stack([ray1, -ray2])   # the two rays as columns
        s, u = np.linalg.lstsq(A, center2, rcond=None)[0]
        closest1 = s * ray1              # closest point on ray 1
        closest2 = center2 + u * ray2    # closest point on ray 2
        points.append((closest1 + closest2) / 2)
        in_front.append(s > 0 and u > 0)
    return np.array(points), np.array(in_front)
```

### The idea

Each matched pixel defines a **ray**: a half-line starting at the camera center, going through the pixel, into the world. The 3D point lies on both rays, so it should be where they cross. Because of noise (pixel positions are never perfectly precise), two rays in 3D almost never cross exactly; they pass each other at a small distance. The **mid-point method** finds the place where the two rays are closest and returns the point halfway between them.

### Line by line

**`K_inv = np.linalg.inv(K)`.** $K$ turns a direction into a pixel, so $K^{-1}$ turns a pixel into a direction (section 1.4). Computed once, outside the loop, because it's the same for all points.

**`center2 = -R.T @ t`.** Where camera 2 is, in camera-1 coordinates. Derivation in section 1.6: from $R C_2 + t = 0$ we get $C_2 = -R^T t$. Camera 1 is at $(0,0,0)$, so it needs no variable.

**`ray1 = K_inv @ [x1, y1, 1]`.** The direction of the ray from camera 1. Points on ray 1: $s \cdot \text{ray1}$ for $s > 0$ (it starts at the origin).

**`ray2 = R.T @ K_inv @ [x2, y2, 1]`.** First `K_inv @ [x2, y2, 1]` gives the direction in **camera 2's** coordinates. But we must work in one coordinate system (camera 1's), so we rotate the direction with $R^T$, which undoes camera 2's rotation (section 1.3). Directions are only rotated, never shifted, because a direction has no position. Points on ray 2: $\text{center2} + u \cdot \text{ray2}$.

**The equation.** If the rays met, there would be $s$ and $u$ with
$$s \cdot \text{ray1} = \text{center2} + u \cdot \text{ray2}
\quad\Longleftrightarrow\quad
s \cdot \text{ray1} - u \cdot \text{ray2} = \text{center2}.$$
As a matrix equation:
$$\underbrace{\begin{bmatrix} | & | \\ \text{ray1} & -\text{ray2} \\ | & | \end{bmatrix}}_{A \;(3 \times 2)}
\begin{bmatrix} s \\ u \end{bmatrix} = \text{center2}.$$
`A = np.column_stack([ray1, -ray2])` builds exactly this $3 \times 2$ matrix $A$, with the two rays as its columns.

That's **3 equations** (one each for $x$, $y$, $z$) with **2 unknowns** ($s$, $u$). Because the rays don't meet exactly, there is no exact solution.

**`np.linalg.lstsq(A, center2, rcond=None)[0]`.** Least squares (section 1.7): it finds the $s, u$ that minimize
$$\big\| s \cdot \text{ray1} - (\text{center2} + u \cdot \text{ray2}) \big\|^2 ,$$
which is the **squared distance between a point on ray 1 and a point on ray 2**. Minimizing it gives exactly the two closest points. That is precisely what the mid-point method needs.

- `lstsq` returns 4 things (solution, residual, rank, singular values). `[0]` takes the solution, `[s, u]`.
- `rcond=None` means "use NumPy's recommended cutoff for treating tiny singular values as zero". Older NumPy versions printed a warning if it was left out. For our well-behaved systems it doesn't change the result.

**Why least squares gives the closest points: the geometry.** The normal equations $A^T A x = A^T b$ say $A^T(Ax - b) = 0$, i.e. both columns of $A$ (ray1 and ray2) are perpendicular to the gap vector $Ax - b$ between the two points. And the shortest segment between two lines is exactly the one that is **perpendicular to both lines**. So the least-squares solution and the closest points are the same thing.

**`closest1`, `closest2`, midpoint.** Plugging $s$ and $u$ back into the ray formulas gives the closest point on each ray. Their average is the 3D point.

**`in_front.append(s > 0 and u > 0)`.** Remember that $K^{-1}[u, v, 1]$ has third component 1 (section 1.4). So $s \cdot \text{ray1}$ has $z$-coordinate exactly $s$: **$s$ is the point's depth in camera 1.** The same holds for $u$ in camera 2 (a rotation doesn't change it). So $s > 0$ and $u > 0$ mean the point is in front of both cameras. This is what the cheirality check counts.

### Why not something simpler?

These are the questions most likely to come up, in the style of "why `pinv`?".

- **Why `lstsq` and not `np.linalg.solve`?** `solve` only works for **square** systems (as many equations as unknowns). Ours is $3 \times 2$. You could turn it into a square $2 \times 2$ system yourself with the normal equations, `np.linalg.solve(A.T @ A, A.T @ b)`. That gives the same answer but is one more formula to explain, and it crashes with an error if the two rays are parallel (the matrix $A^T A$ is then singular).
- **Why not `np.linalg.inv(A.T @ A) @ A.T @ b` (the textbook formula)?** Same problem, and computing $A^T A$ squares the condition number (it makes rounding errors worse). Explicitly inverting matrices is generally avoided in numerical code.
- **Why not `np.linalg.pinv(A) @ b`?** The pseudo-inverse gives exactly the same result; `lstsq` and `pinv` both use SVD internally. `lstsq` is the function made for this exact problem: it solves directly without first building the pseudo-inverse matrix. It's also robust to the degenerate case: if the rays are parallel, it returns a sensible minimum-norm solution instead of crashing.
- **Why not the closed-form formula with cross products?** There is one ($s = \frac{(C_2 \times d_2) \cdot (d_1 \times d_2)}{\|d_1 \times d_2\|^2}$ and similar), but it's harder to explain and divides by zero for parallel rays.
- **Why not linear (DLT) triangulation, as in the practice notebook, or `cv2.triangulatePoints`?** The task explicitly requires the mid-point method. The mid-point method is also the most intuitive: it's pure geometry (rays, closest points, middle) that you can draw on a whiteboard.
- **What is the weakness of the mid-point method?** It minimizes the distance **in 3D**, not the error in **pixels** (the reprojection error). The "optimal" method would minimize the pixel error, which needs nonlinear optimization (that's the bonus task). For calibrated cameras with small noise, the mid-point result is close to it.
- **Why a Python loop instead of vectorized NumPy?** Readability. Each iteration is one point with one clear geometric meaning. A few thousand iterations take well under a second.

## 3.9 Step 6: Filtering, visualization, saving

### Removing outliers

```python
distance = np.linalg.norm(points, axis=1)
keep = in_front & (distance < 3 * np.median(distance))
points, p1 = points[keep], p1[keep]
```

- **What:** keeps only points that are in front of both cameras **and** not more than 3 times farther away than a typical point.
- **`np.linalg.norm(points, axis=1)`:** the length of each row, i.e. each point's distance from camera 1 (which is at the origin).
- **`&`:** element-wise "and" of two True/False arrays.
- **Why far points are bad:** when the two rays are almost parallel (a point far away, or a match that's slightly wrong), a tiny pixel error moves the crossing point a huge distance along the rays. Such points end up far away and in wrong places.
- **Why the median and not the mean (simpler)?** A few extremely far points would pull the mean up, so the filter would let them through. The median is the "middle" value and isn't affected by a few extreme values (it's robust).
- **Why 3×:** a simple, generous limit that removes clearly wrong points but keeps the object and its background.

### Depth visualization

```python
depth = points[:, 2]
for (x, y), z in zip(p1, depth):
    v = int(255 * (z - depth.min()) / (depth.max() - depth.min()))
    cv2.circle(vis, (int(x), int(y)), 4, (255 - v, 0, v), -1)
```

- **What:** draws every reconstructed point on image 1, colored by its depth: blue = near, red = far.
- **`points[:, 2]`:** the third column ($Z$), which is the depth in camera 1.
- **The formula:** scales depth to 0 (nearest point) to 255 (farthest point).
- **`(255 - v, 0, v)`:** OpenCV colors are **BGR** (blue, green, red), so near points get much blue and far points much red. `-1` means a filled circle.
- **Why:** this is the visualization of the triangulation step. If the object is blue and the background red, the 3D result is plausible.

### Colors and the PLY file

```python
colors = [img1[int(y), int(x)] for x, y in p1]
save_ply(f"output/cloud_{i}.ply", points, colors)
```

- **`img1[int(y), int(x)]`:** the pixel color at the point's position in image 1. **Note the order: row ($y$) first, then column ($x$),** because images are stored row by row.
- **`save_ply`:** writes a text file: a header that says how many points there are and what each line contains, then one line `x y z r g b` per point. In the loop `(b, g, r)` is unpacked from OpenCV's BGR order and written as `r g b`, because PLY expects RGB.
- **Why PLY:** a simple, widely supported format that MeshLab, CloudCompare and Blender can open. The task requires it.
- **Why ASCII and not binary PLY?** It's human-readable and can be written with plain `f.write`. Binary would be smaller, but our clouds only have a few thousand points.

\newpage

# Part 4: Limitations and likely questions

**Why is the result's scale unknown?**
Images can't distinguish a big scene photographed from far apart from a small scene photographed from close together. $t$ has length 1, so the units are "camera distance". A known size in the scene (for example a ruler) would fix it.

**Why is there a separate point cloud per pair, and not one merged cloud?**
Each pair has its own coordinate system (its camera 1) and its own scale (its baseline is 1). Merging would require finding the rotation, translation **and scale** between the clouds from shared 3D points (point cloud registration, e.g. the Umeyama method). That's the next pipeline step, which we didn't implement.

**What is the bonus task (bundle adjustment)?**
A numerical optimization that adjusts all camera poses and all 3D points together, to minimize the reprojection error (the pixel distance between where each 3D point projects and where it was detected) in all images. It fixes the small errors of the mid-point method and of the pose. We didn't implement it.

**When does the pipeline fail?**

- **Flat scene** (for example a photo of a poster): for points that all lie on one plane, $F$ is not uniquely determined (degenerate configuration). Keep some depth in the scene, such as an object on a table with a background.
- **No texture** (white walls, plain objects): no features, so no matches.
- **Too little movement** between photos: the rays are almost parallel and depth becomes very inaccurate.
- **Too much movement:** the photos look too different and SIFT can't match them.
- **Different camera settings** (zoom, other lens, portrait vs. landscape) between calibration and scene photos: $K$ is wrong.

**How do you know the result is correct?**

- Calibration error below about 1 pixel.
- In the epipolar line image, the dots lie on their lines.
- In the depth image, near objects are blue and far ones red.
- The PLY looks like the object in MeshLab.

**What's the difference between $F$ and $E$?**
$F$ works with pixels and contains the camera internals ($K$) and the motion. $E$ works with directions (calibrated coordinates) and contains only the motion. $E = K^T F K$.

**What is the reprojection error?**
Take a 3D point, project it into an image with $K$, $R$, $t$, and measure the pixel distance to where the point was actually detected. Small error means the 3D model explains the photos well. It's used in calibration (the printed `error`) and would be minimized in bundle adjustment.

\newpage

# Glossary

| Term | Meaning |
|------|------------------|
| **Baseline** | The distance between the two camera centers. Set to 1 in our reconstruction. |
| **BGR** | OpenCV's color order: blue, green, red (most other software uses RGB). |
| **Calibration** | Finding a camera's $K$ and distortion. |
| **Cheirality** | The requirement that 3D points are in front of the cameras. Used to pick the correct pose. |
| **Descriptor** | A vector of numbers describing what the area around a keypoint looks like (128 numbers for SIFT). |
| **Distortion** | The lens bending straight lines, mostly near the image edges. |
| **Epipolar line** | The line in image 2 on which the match of a pixel from image 1 must lie. |
| **Essential matrix $E$** | Relation between the two views in camera coordinates; contains only $R$ and $t$. |
| **Fundamental matrix $F$** | Relation between the two views in pixels: $x_2^T F x_1 = 0$. |
| **Homogeneous coordinates** | Writing a pixel as $(u, v, 1)$ so shifts can be done with matrix multiplication. |
| **Inlier / outlier** | A data point that agrees / disagrees with the model (correct / wrong match). |
| **Intrinsics, $K$** | Camera properties: focal length and principal point. |
| **Keypoint** | A distinctive spot in an image that can be found again in another image. |
| **Least squares** | Solving an over-determined system by minimizing the sum of squared errors. |
| **Pose ($R$, $t$)** | Rotation and translation of camera 2 compared to camera 1. |
| **Principal point** | The pixel where the camera's optical axis hits the image ($c_x, c_y$). |
| **RANSAC** | Robust fitting: try models from random small samples, keep the one most data agrees with. |
| **Ratio test** | Keep a match only if the best candidate is clearly better than the second best. |
| **Ray** | Half-line from a camera center through a pixel into the world. |
| **Reprojection error** | Pixel distance between a projected 3D point and its detected position. |
| **SIFT** | Scale-Invariant Feature Transform: a keypoint detector and descriptor. |
| **SVD** | Splitting a matrix into rotation, stretch, rotation: $M = U\Sigma V^T$. |
| **Triangulation** | Computing a 3D point from its pixel positions in two (or more) images. |
