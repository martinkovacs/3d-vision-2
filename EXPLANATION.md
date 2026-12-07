# 3D Reconstruction: Explained Simply

*How `calibrate.py` and `reconstruct.py` work: what each step does, why it's there, and how it works.*

**How to use this document:** read it top to bottom once. Every step has a short **What / Why / How**, and a purple box with questions the teacher might ask, with short answers. The last pages have a cheat sheet of the Python details and a 2-minute summary you can say out loud.

## The whole project in 30 seconds

> [!NOTE]
> We take photos of an object from different positions and compute where points of the object are in 3D. The result is a colored point cloud saved as a `.ply` file.

The pipeline:

1. **Calibrate the camera** with chessboard photos, which gives the camera matrix `K` and the lens distortion.
2. **Undistort** the object photos.
3. **Find and match features** (SIFT): which pixel in photo 2 shows the same spot as a pixel in photo 1.
4. **Fundamental matrix `F`** with RANSAC, which also throws away wrong matches.
5. **Essential matrix** `E = Kᵀ · F · K`.
6. **Camera pose**: split `E` into 4 possible camera positions and keep the one that puts the points in front of both cameras.
7. **Mid-point triangulation**: for each match, two rays, take the middle of where they come closest.
8. **Color the points and save them as PLY.**

## The big idea (no math)

A photo is flat. A single pixel only tells you the **direction** in which the camera saw something, not how far away it was. That's why one photo can't give you 3D.

With a **second photo from a different position**, you get a second direction towards the same spot. Where the two directions cross is the 3D point. Your two eyes work the same way, which is how you see depth.

To do this, we need three things:

| We need to know... | How we get it | Step |
|---|---|---|
| how the camera turns directions into pixels | calibration → `K` | calibrate.py |
| which pixels in the two photos show the same spot | SIFT feature matching | step 2 |
| where camera 2 was compared to camera 1 | from the matches: `F` → `E` → `R`, `t` | steps 3–5 |

## Words you need

| Word | Simple meaning |
|---|---|
| **K** (camera matrix) | The camera's "settings": focal length (zoom) and image center. Turns a direction into a pixel. |
| **Distortion** | The lens bends straight lines a little, mostly near the edges. |
| **Feature / keypoint** | A distinctive spot in an image (corner, blob) that can be found again in another photo. |
| **Descriptor** | 128 numbers describing what a keypoint looks like, like a fingerprint. |
| **Match** | A pair of pixels (one in each photo) showing the same spot. |
| **Outlier** | A wrong match. |
| **F** (fundamental matrix) | Describes how the two photos relate, in pixels. |
| **E** (essential matrix) | The same as F, but with the camera settings `K` removed. Contains only the camera movement. |
| **R, t** (pose) | How camera 2 is **r**otated and in which direction it moved (**t**ranslation) compared to camera 1. |
| **Ray** | A line from the camera through a pixel, out into the world. |
| **Triangulation** | Computing a 3D point from two rays. |
| **PLY** | A simple text file format for point clouds. |

## Five math ideas you need

**1. `@` means "apply a matrix".** `M @ v` transforms the vector `v` with the matrix `M` (rotate it, scale it, ...). `.T` is the transpose (rows become columns).

**2. A rotation is undone by its transpose.** If `R` rotates something, `R.T` rotates it back. That's why the code uses `R.T` instead of `np.linalg.inv(R)`: for rotations they're the same, and `R.T` is simpler.

**3. `K` turns directions into pixels; `K⁻¹` turns pixels into directions.**

- A 3D point at `(X, Y, Z)` lands on pixel `u = fx · X/Z + cx` (and the same for `v`). Dividing by `Z` (the depth) is why far things look small.
- Going backwards, `K⁻¹ · [u, v, 1]` gives the direction `(X/Z, Y/Z, 1)`. We know the direction but **not the depth**. That's the information a single photo loses.
- The extra `1` in `[u, v, 1]` is a math trick (homogeneous coordinates) that lets `K` include the shift to the image center in one matrix multiplication.

**4. Least squares = the best compromise.** When there are more equations than unknowns and no exact solution exists, least squares picks the answer with the smallest total (squared) error. Example: "x = 2 and x = 4" has no solution, but the best compromise is x = 3.

**5. RANSAC = trust what most agree on.** If some of your data is wrong:

1. pick a small random group of data points,
2. compute an answer from just them,
3. count how many of *all* data points agree with that answer,
4. repeat many times, and keep the answer with the most agreement.

Think of it as asking witnesses: some are lying, but the liars don't agree with each other, so the story most witnesses agree on is the true one.

> [!TIP]
> **SVD** (singular value decomposition) is a standard matrix tool that OpenCV and NumPy use inside many functions (computing `F`, splitting `E`, least squares). You don't need to compute it, only to know it's the reliable "workhorse" behind these functions.

<div class="pagebreak"></div>

## Part 1: `calibrate.py`

**What:** finds the camera matrix `K` and the lens distortion of your phone camera, using 10–20 photos of a chessboard.

**Why:** everything later needs `K` to turn pixels into directions. Without it, we could never compute real 3D positions.

**How it works:**

1. **Resize** each photo to 1000 pixels wide (`load`). It's faster, and `K` is measured in pixels, so all images must have the **same size** in both scripts (that's why `WIDTH` is the same in both).
2. **Describe the board in 3D:** `board` lists the corner positions on the flat board: `(0,0,0), (1,0,0), (2,0,0), …`. The board is flat, so `z = 0` everywhere.
3. **Find the corners in each photo** with `cv2.findChessboardCorners` (on a grayscale image, since color isn't needed).
4. **`cv2.calibrateCamera`** gets the 3D corners and their pixel positions in all photos, and finds the `K` and distortion that explain them best.
5. **Save** `K` and the distortion (`dist`) to `calibration.npz`.

```python
error, K, dist, _, _ = cv2.calibrateCamera(points_3d, points_2d, image_size, None, None)
```

- `error`: how well it worked, in pixels. **Below about 1 pixel is good.**
- `K`: the camera matrix: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`.
- `dist`: 5 numbers describing how the lens bends the image.
- `_, _`: the board's position in each photo. We don't need them.
- `None, None`: "no starting guess for K and dist".

**What `calibrateCamera` does inside (Zhang's method):** for each photo it computes how the flat board maps onto the image. From several photos taken at different angles it gets a first estimate of `K`, then improves all values together until the projected corners land as close as possible to the detected ones. The remaining distance is the `error` it returns (the **reprojection error**).

> [!IMPORTANT]
> **Why a chessboard?** Its corners are sharp and easy to find exactly, and we know their exact layout. Calibration needs "known 3D points + where they appear in the photo".
>
> **Why photos from many different angles?** From straight-on photos alone, "zoomed in and far away" looks the same as "zoomed out and close". Tilted views remove this confusion.
>
> **Why doesn't the size of the squares matter?** A board twice as big and twice as far away looks the same. The square size only changes the board's distance, not `K`.
>
> **Why not use `cornerSubPix` for more precise corners?** It would refine the corners to a fraction of a pixel. We skipped it to keep the code short, and the error was already below 1 pixel.

<div class="pagebreak"></div>

## Part 2: `reconstruct.py`

The script goes through the photos in pairs of neighbours: (1, 2), (2, 3), and so on. Neighbouring photos look the most alike, so they have the most matches. Each pair gives its own point cloud.

### Step 1: Undistort

```python
img1 = cv2.undistort(load(paths[i]), K, dist)
```

- **What:** removes the lens distortion, so straight lines become straight again.
- **Why:** all the geometry that follows assumes a "perfect" camera, where straight lines stay straight. Distortion would make it slightly wrong.
- **How:** for every pixel of the new image, OpenCV calculates where it came from in the distorted image and copies that color.

> [!IMPORTANT]
> **Could you skip it?** Phones already correct most distortion, so it would often still work. But the task requires the step, and it's one line.

### Step 2: Features and matching

```python
sift = cv2.SIFT_create()
kp1, desc1 = sift.detectAndCompute(img1, None)
```

- **What:** SIFT finds distinctive spots (keypoints) and describes each with 128 numbers (descriptor).
- **Why:** to find the same spot in both photos, we need spots that can be recognized again, and a "fingerprint" to compare them.
- **How:** SIFT looks for blobs at many sizes, so it finds the same spot whether it's near (big) or far (small). It rotates each spot to a standard orientation before describing it, so it also works if the camera is tilted. That's why it handles "walking around an object" well.
- `None` = no mask: search the whole image.

```python
matches = cv2.BFMatcher().knnMatch(desc1, desc2, k=2)
good = [m for m, n in matches if m.distance < 0.75 * n.distance]
```

- **What:** for each keypoint in photo 1, find the most similar one in photo 2, and keep only the confident matches.
- **How:** `BFMatcher` ("brute force") compares every descriptor with every other one. `k=2` returns the **best** (`m`) and **second best** (`n`) candidate.
- **The ratio test:** keep the match only if the best is clearly better than the second best (`m.distance < 0.75 * n.distance`).
- **Why the ratio test:** with repeating patterns (two similar windows), a spot has several look-alikes. If the best and second best are almost equally good, we can't tell which is right, so we drop it.

For the matches picture we draw every n-th match (`good[::n]`, about 100 in total), so the lines are spread over the whole image. The next two lines turn the matches into two lists of pixel positions, `p1` and `p2`: row `i` of `p1` and row `i` of `p2` are the same spot.

> [!IMPORTANT]
> **Why SIFT and not ORB (faster)?** SIFT is more accurate and more robust when the viewpoint changes. We only have a few photos, so speed doesn't matter, but every wrong match hurts.
>
> **Why not just take the best match for each point?** Then even points that aren't visible in photo 2 would get a (wrong) match. The ratio test removes most of those.
>
> **Why 0.75?** It's the common value. Lowe, who invented SIFT, suggested 0.7–0.8. Lower values give fewer but safer matches.

### Step 3: Fundamental matrix F

```python
F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC)
correct = mask.ravel() == 1
p1, p2 = p1[correct], p2[correct]
```

**What `F` means.** A pixel in photo 1 means "the point is somewhere along this ray". Seen from camera 2, that ray looks like a **line** in photo 2, the **epipolar line**. The real match must lie on that line. `F` is the 3×3 matrix that turns a pixel of photo 1 into its line in photo 2.

![Epipolar line](docs/epipolar.svg)

As a formula: for every correct match, `x₂ᵀ · F · x₁ = 0`. That's just "pixel `x₂` lies on the line `F · x₁`".

**How it's computed.**

- Each match gives one equation about the 9 numbers in `F`. With 8 matches you can solve for `F`: the **8-point algorithm** from the practice notebook.
- **RANSAC** (math idea 5) repeats this with random small groups of matches and keeps the `F` that the most matches agree with. "Agree" means the match lies close to its line.
- **Why there is a board behind each object in my photos:** if almost all matches lie on **one flat surface** (like the floor), many different `F` matrices fit them almost equally well, and RANSAC can pick a wrong one. The camera pose is then wrong, and the reconstructed floor comes out bent. The board standing behind the object adds a second surface at an angle, which makes the right `F` stand out.

**What the lines do.**

- `mask`: for each match, 1 = correct (agrees with `F`), 0 = wrong.
- `mask.ravel() == 1`: `mask` comes as a column. `.ravel()` flattens it into a simple list, and `== 1` turns it into True/False.
- `p1[correct]`: keeps only the rows where `correct` is True.

**Why:** we need `F` to get `E` and the camera pose, and RANSAC gives us a clean set of correct matches. A wrong match would create a 3D point in a random place.

**The epipolar line picture:** we draw the lines of every n-th match (`p1[::step]`, about 20 in total) into photo 2, so they are spread over the image. If the red dots (real matches) lie on the green lines, `F` is correct. A line `a·x + b·y + c = 0` is drawn from its point at the left edge (`x = 0`) to its point at the right edge (`x = WIDTH`). That's what `y_left` and `y_right` compute.

> [!IMPORTANT]
> **Why RANSAC and not the plain 8-point algorithm on all matches (simpler)?** The plain version tries to fit *all* matches a little. Even after the ratio test, 10–30% of matches are wrong, and they would pull `F` far off. RANSAC ignores them instead of averaging them in.
>
> **Why do some image pairs give a bent floor?** In my first photos the scene was almost only the flat carpet. For points on one plane, `F` is not uniquely determined, so RANSAC often picked a wrong `F`, and the floor came out bent in 13 of 15 pairs. I reshot the objects with a board standing behind them, which adds a second surface. Now 11 of 20 pairs are correct, and every object has at least two good pairs. The failed pairs are easy to spot: the floor is folded, and usually the object is missing.
>
> **How do you know which pairs are good?** In a correct cloud the floor is flat and the object stands on it. I checked this by looking at the point clouds from the side (and by measuring how far the floor points are from a flat plane).
>
> **Couldn't you compute `E` directly, since you know `K`?** Yes, `cv2.findEssentialMat` would even be a bit more stable. But the task explicitly asks for the fundamental matrix.

### Step 4: Essential matrix E

```python
E = K.T @ F @ K
```

- **What:** turns `F` into `E`.
- **Why:** `F` mixes two things: the camera's settings (`K`) and how the camera moved (`R`, `t`). `E` is the same relationship with `K` removed, so it **only contains the movement**. That's why we can split `E` into `R` and `t` in the next step, but not `F`.
- **How:** `F` works with pixels and `E` with directions. Since `direction = K⁻¹ · pixel`, the two are connected by `F = K⁻ᵀ · E · K⁻¹`. Multiplying both sides with `Kᵀ` on the left and `K` on the right gives `E = Kᵀ · F · K`.
- The same `K` appears on both sides because both photos come from the same camera.

> [!IMPORTANT]
> **The notebook "forces" E's singular values to (σ, σ, 0). Why don't you?** `cv2.decomposeEssentialMat` only uses the parts of `E` that don't depend on those values, so it gives the same result.

### Step 5: Camera pose (R, t)

```python
R1, R2, t = cv2.decomposeEssentialMat(E)
t = t.ravel()
options = [(R1, t), (R1, -t), (R2, t), (R2, -t)]
counts = [triangulate(p1, p2, K, R, t)[1].sum() for R, t in options]
R, t = options[np.argmax(counts)]
points, in_front = triangulate(p1, p2, K, R, t)
```

- **What:** finds how camera 2 is rotated (`R`) and in which direction it moved (`t`).
- **How:** `decomposeEssentialMat` splits `E` (using SVD) into **2 possible rotations** and **1 direction** that could also point the opposite way. That's **4 possible camera poses**, and all 4 fit the matches equally well mathematically.
- **Choosing the right one:** in 3 of the 4 options the points would end up **behind** a camera, which is impossible. So we triangulate with each option, count the points in front of both cameras, and keep the winner.

**The Python details:**

- `t.ravel()`: OpenCV gives `t` as a column. `.ravel()` makes it a simple list of 3 numbers.
- `triangulate(...)[1]`: `triangulate` returns two things, `(points, in_front)`. `[1]` takes the second one, a True/False list.
- `.sum()`: True counts as 1, so this is "how many points are in front".
- `np.argmax(counts)`: the **position** of the biggest number (0–3), i.e. which option won.

> [!IMPORTANT]
> **Why are there 4 options?** The math of `E` can't tell whether camera 2 moved left or right (the sign of `t`), and there are two rotations that both fit (they differ by a half turn).
>
> **Why count all points instead of checking one?** One point could be a wrong match. A majority vote over hundreds of points is reliable.
>
> **Why does `t` have length 1? How far apart were the cameras?** From photos alone you can't know. A twice-as-big scene photographed from twice as far apart looks exactly the same. So the point cloud has the right **shape** but an unknown **scale**.
>
> **Why not `cv2.recoverPose`, which does all this in one line?** It would hide the decomposition and use OpenCV's own triangulation inside. The task asks for the decomposition and the mid-point method.

<div class="pagebreak"></div>

### The triangulate function (mid-point method)

This is the most important function. It's the step the task names explicitly.

![Mid-point triangulation](docs/midpoint.svg)

**The idea:** each match gives two rays, one from each camera through its pixel. The 3D point lies on both rays. Because pixel positions are never perfectly exact, the two rays **almost** meet but miss each other slightly. So we find the spot where they come closest, and take the **middle of the gap**.

```python
K_inv = np.linalg.inv(K)   # turns a pixel into a direction
center2 = -R.T @ t         # camera 2 position (camera 1 is at 0,0,0)
for (x1, y1), (x2, y2) in zip(pixels1, pixels2):
    ray1 = K_inv @ [x1, y1, 1]          # pixel -> direction from camera 1
    ray2 = R.T @ K_inv @ [x2, y2, 1]    # pixel -> direction from camera 2
    A = np.column_stack([ray1, -ray2])   # the two rays as columns
    s, u = np.linalg.lstsq(A, center2, rcond=None)[0]
    closest1 = s * ray1              # closest point on ray 1
    closest2 = center2 + u * ray2    # closest point on ray 2
    points.append((closest1 + closest2) / 2)
    in_front.append(s > 0 and u > 0)
```

**Line by line:**

1. **`K_inv`**: turns a pixel into a direction (math idea 3). Computed once, since it's the same for all points.
2. **`center2 = -R.T @ t`**: where camera 2 is. Camera 1 sits at `(0, 0, 0)`, so it needs no variable. Why this formula: camera 2's center is the point that is at `(0, 0, 0)` *for camera 2*. Converting between the cameras is `point_for_cam2 = R · point + t`. Setting that to 0 and solving gives `point = −Rᵀ · t`.
3. **`ray1`**: the direction from camera 1 through pixel 1. Points on ray 1 are `s · ray1`.
4. **`ray2`**: the direction from camera 2 through pixel 2. `K_inv` gives it in camera 2's own view, then `R.T` turns it into camera 1's view, so both rays use the same coordinates. Points on ray 2 are `center2 + u · ray2`.
5. **`A` and `lstsq`**: if the rays met exactly, then `s · ray1 = center2 + u · ray2`, which can be rewritten as `s · ray1 − u · ray2 = center2`. That's **3 equations** (x, y, z) with **2 unknowns** (`s`, `u`). The rays miss each other, so there's no exact solution, and least squares (math idea 4) finds the `s` and `u` with the **smallest gap** between the two points. That is exactly "where the rays are closest". `A` just holds the two rays as its two columns.
6. **`closest1`, `closest2`**: plug `s` and `u` back in to get the closest point on each ray.
7. **Midpoint**: their average is our 3D point.
8. **`s > 0 and u > 0`**: `s` and `u` are how far along each ray the point is, which is its **depth** in each camera. Positive means "in front of the camera". This is what step 5 counts.

**`lstsq` details:** it stands for **l**ea**st sq**uares. It returns 4 things, and `[0]` takes the first, the solution `[s, u]`. `rcond=None` just means "use NumPy's recommended setting" (older versions printed a warning without it).

> [!IMPORTANT]
> **What's the math behind `lstsq`?** It finds the `s`, `u` that make `‖A · [s, u] − center2‖²` as small as possible. That expression is the squared length of the gap between the two points. The smallest gap is where the connecting line is **perpendicular to both rays**, which is exactly the closest-points condition.
>
> **Why `lstsq` and not `np.linalg.solve` (simpler)?** `solve` only works when there are as many equations as unknowns (a square matrix). We have 3 equations and 2 unknowns. You could make it square by hand with `solve(A.T @ A, A.T @ b)`, but that's an extra formula, and it crashes if the two rays are parallel.
>
> **Why not `np.linalg.pinv`?** `pinv(A) @ center2` gives exactly the same answer. `lstsq` is the function made for this exact problem, it doesn't need to build the pseudo-inverse first, and it doesn't crash on parallel rays.
>
> **Why mid-point and not the linear triangulation from the notebook, or `cv2.triangulatePoints`?** The task requires the mid-point method. It's also the most intuitive: pure geometry you can draw on a whiteboard.
>
> **What's its weakness?** It minimizes the gap in 3D, not the error in pixels. The "perfect" method would minimize the pixel error (the reprojection error), which needs numerical optimization (that's the bonus task). For small errors, the mid-point result is very close.
>
> **Why a Python loop?** Readability: one point per iteration. A few thousand points still take under a second.

### Step 6: Filter, visualize, save

```python
distance = np.linalg.norm(points, axis=1)
keep = in_front & (distance < 3 * np.median(distance))
points, p1 = points[keep], p1[keep]
```

- **What:** keeps the points that are in front of both cameras **and** not extremely far away.
- `np.linalg.norm(points, axis=1)`: each point's distance from camera 1.
- `&`: "and" for two True/False lists.
- **Why far points are bad:** when two rays are almost parallel, a tiny pixel error moves the crossing point very far. These points are wrong.

> [!IMPORTANT]
> **Why the median and not the average?** A few extremely far points would pull the average up, and then they'd pass the filter. The median (the middle value) isn't affected by a few extreme values.
>
> **Why 3 times?** A simple, generous limit: it removes the clearly wrong points but keeps the object and background.

**Depth picture:** every 3D point is drawn on photo 1, blue = near, red = far. `v` scales the depth to 0–255, and `(255 - v, 0, v)` is the color. OpenCV uses **BGR** order (blue, green, red), so near points get more blue. If the object is blue and the background red, the 3D result makes sense.

**Saving:**

- `img1[int(y), int(x)]` is the pixel color of each point. Note the order: **row (y) first, then column (x)**.
- `save_ply` writes a text file: a short header (how many points, what each line contains), then one `x y z r g b` line per point. It swaps BGR to RGB, because PLY expects RGB.
- **Why PLY?** The task requires it, and MeshLab, CloudCompare and Blender can open it.

<div class="pagebreak"></div>

## Python cheat sheet

| Code | Meaning |
|---|---|
| `A @ B` | matrix multiplication |
| `M.T` | transpose (rows ↔ columns); for a rotation, it's the inverse |
| `np.linalg.inv(K)` | inverse matrix |
| `img.shape[:2]` | `(height, width)`: height first, because images are rows of pixels |
| `img[y, x]` | the pixel at row `y`, column `x` |
| `.ravel()` | flatten into a simple 1D list |
| `.reshape(-1, 3)` | rearrange into rows of 3 numbers; `-1` = "work out how many rows" |
| `array[mask]` | keep only the rows where `mask` is True |
| `a & b` | element-wise "and" of two True/False arrays |
| `.sum()` on True/False | counts the Trues |
| `np.argmax(list)` | position of the biggest value |
| `func(...)[1]` | the second thing a function returns |
| `_` | a value we don't need |
| `None` in OpenCV calls | "no mask" / "no starting guess" |
| BGR | OpenCV's color order: blue, green, red |

## More questions the teacher might ask

**How do you know the result is correct?**
Calibration error below 1 pixel; in the epipolar picture the dots lie on their lines; in the depth picture near things are blue and far things red; and the PLY looks like the object.

**What's the difference between F and E?**
`F` works with pixels and contains both the camera settings and the movement. `E` works with directions, contains only the movement, and can be split into `R` and `t`. `E = Kᵀ · F · K`.

**What is the reprojection error?**
Project a 3D point back into the photo and measure how many pixels it lands from where it was actually detected. Small means the 3D result explains the photo well.

**Why is each pair a separate point cloud?**
Each pair has its own coordinate system and its own unknown scale. Merging would need the rotation, shift and **scale** between the clouds (point cloud registration). We didn't implement it.

**What would bundle adjustment (the bonus) do?**
Adjust all camera poses and all 3D points together to make the reprojection error as small as possible in all photos.

**When does it fail?**

- A flat scene (like a poster, or a small object on a big floor): `F` can't be determined reliably from points that (almost) all lie on one plane.
- Objects without texture (plain white): no features to match.
- Too little movement between photos: the rays are almost parallel, so depth is very inaccurate.
- Too much movement: the photos look too different to match.
- Different camera settings (zoom, lens, portrait vs. landscape) than during calibration: `K` is wrong.

## The 2-minute summary (say this out loud)

> First I calibrate the camera with chessboard photos. `calibrateCamera` gives me the camera matrix `K` and the lens distortion.
>
> Then for each pair of neighbouring photos: I undistort them, find SIFT features, and match them with the ratio test. From the matches I compute the fundamental matrix `F` with RANSAC, which also removes wrong matches. The epipolar line picture shows that `F` is correct.
>
> I turn `F` into the essential matrix with `E = Kᵀ F K`. Splitting `E` gives four possible camera poses. I triangulate with each one and keep the pose that puts the most points in front of both cameras.
>
> For triangulation I use the mid-point method: every match gives two rays, which almost meet. Least squares finds where they come closest, and I take the middle. Finally I remove far-away outliers, color each point from the photo, and save the point cloud as a PLY file.
