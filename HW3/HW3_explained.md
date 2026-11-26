# HW3 – Keypoints: explained

> The statement for this lab is not in the folder. The "what the homework asks" part below is reconstructed from the sections of `HW3.ipynb`.
> (The course website has an older 2023 Lab 4 "Keypoints" that asks you to find a logo on clothing. Your version is different.)

## 1. What the homework asks

**Part 1 – on `lena.tif`**
- a. Detect keypoints with several methods and plot them.
- b. Count the keypoints and show where they are (8 × 8 grid of regions).
- c. Match the keypoints of the original image with a **blurred** version (mean and Gaussian blur).
- d. Same thing with a **rotated** version.
- e. Same thing with a **noisy** version.
- Matching is done with **brute force** and with **kNN**.

**Part 2 – location classification (`IIT_DB_selectie`)**
- a. Compute keypoints and descriptors for all train and test images.
- b.–d. Classify each test image by matching it against all train images and taking the label of the best match, with a tie rule ("parity").
- e. Report the accuracy and the confusion matrix.

## 2. The general pipeline

Every keypoint task follows the same 5 steps:

1. Convert to grayscale.
2. **Detect** keypoints: pixels whose neighborhood is distinctive (corners, blobs).
3. **Describe** them: turn the neighborhood into a fixed-length vector (descriptor).
4. **Match** descriptors between two images.
5. Interpret the matches (count them, classify, etc.).

**Detector vs descriptor.** Harris, Shi-Tomasi and FAST only *detect*; they give no descriptor. SIFT and ORB do both. That is why only SIFT and ORB are used for matching in 1c–e and Part 2.

## 3. Theory of each method

| Method | Idea | Output |
|---|---|---|
| **Harris** | Shift a small window in every direction. If the intensity changes a lot in *all* directions, it is a corner. This is measured with the structure tensor M (built from image gradients): R = det(M) − k·trace(M)². R is large when both eigenvalues of M are large. | corners |
| **Shi-Tomasi** | Same tensor M, but the score is min(λ₁, λ₂). It is a simpler and often more stable criterion than Harris. | corners |
| **FAST** | Look at the 16 pixels on a circle around p. If enough *contiguous* ones are all brighter or all darker than p by a threshold, p is a corner. It uses no gradients, so it is very fast and returns many points. | corners |
| **SIFT** | Builds a scale space (image blurred at increasing σ) and the Difference of Gaussians. Keypoints are extrema in (x, y, scale). Each keypoint gets a dominant gradient orientation. The **descriptor** is 4×4 cells × 8 orientation bins = **128 floats**. | scale- and rotation-invariant blobs + float descriptor |
| **ORB** | Oriented FAST (with Harris ranking to keep the best N) + rotated **BRIEF**. The descriptor is **256 bits**, made of intensity comparisons between pixel pairs. | rotation-invariant corners + binary descriptor |

**Why SURF, BRISK, AKAZE and KAZE are missing:** SURF is patented and not in the standard OpenCV build. In OpenCV 5, which you have, the others were moved out of the main module.

### Matching

- **Distance:** SIFT uses Euclidean distance (`NORM_L2`) because its descriptors are floats. ORB uses Hamming distance (the number of different bits) because its descriptors are binary.
- **Brute force + cross check:** a pair (a, b) is kept only if b is a's nearest neighbour **and** a is b's nearest neighbour. It always produces matches, even between unrelated images.
- **kNN (k = 2) + Lowe's ratio test:** for each descriptor, find its 2 nearest neighbours. The match is kept only if `d1 < 0.75 · d2`, meaning the best match is clearly better than the second best. This throws away ambiguous matches, so you get **fewer but more reliable** matches.

## 4. Results explained

### 1a–b: keypoint counts and positions

| Method | Keypoints | Why |
|---|---|---|
| FAST | 3602 | simple test, no limit set |
| SIFT | 1100 | no limit, depends on contrast threshold |
| Shi-Tomasi, ORB | 1000 | **capped** by the parameter `1000` in the code |
| Harris | 372 | `qualityLevel=0.01` keeps only points with a response ≥ 1% of the strongest. The Harris response is very peaky, so few points pass. |

The 8×8 grids show that all methods put their keypoints on **textured** areas (hair, hat feathers, eyes) and almost none on **smooth** areas (skin, background). That is the definition of a keypoint: smooth regions have no gradient, so nothing is distinctive there.

### 1c: blur

- Blur removes high frequencies, and keypoints *are* high-frequency structure. So the number of keypoints and matches drops as the kernel grows (SIFT: 748 → 209 → 77 keypoints with mean 3/7/15).
- **Mean blur hurts more than Gaussian of the same size.** For a k×k kernel, the box (mean) filter has standard deviation √((k²−1)/12) ≈ 2.0 for k = 7. OpenCV's Gaussian with σ = 0 picks σ = 0.3·((k−1)/2 − 1) + 0.8 ≈ 1.4. So "7×7 mean" is a stronger blur than "7×7 Gaussian". *(Formula from the OpenCV `getGaussianKernel` docs; the box-filter σ is standard math.)*
- ORB always reports 1000 keypoints when it can find them, because it keeps the top 1000. Look at the **matches**, not the keypoint count, for ORB.

### 1d: rotation

- At 90° and 180°, SIFT gets about 1019 matches out of 1100, almost perfect. Lena is a **square** 512×512 image, so a 90°/180° rotation only moves pixels around: no interpolation and nothing is cut off.
- At 15° and 45°, the corners of the image fall outside the frame and every pixel is interpolated. So you get fewer matches, but still about 65–70%, because both SIFT and ORB assign an orientation to each keypoint (rotation invariance).

### 1e: noise

- SIFT finds **more** keypoints as the noise grows (1136 → 1398), because noise creates fake extrema. Those keypoints don't exist in the original, so the matches **drop**.
- kNN drops much faster than BF (SIFT at σ = 50: 358 BF vs 95 kNN). Noisy descriptors become ambiguous, the ratio test rejects them, and cross check does not.
- In these runs, ORB keeps more matches than SIFT under strong noise. *(Inference: ORB ranks corners by Harris score and keeps only the 1000 strongest, which tend to be real structure, not noise. BRIEF also compares pixels of a smoothed patch.)*

### Part 2: location classification

The method is a **1-nearest-neighbour classifier**: the "similarity" between two images is their number of matches. A test image gets the label of the train image with the most matches. When several train images tie with different labels, it takes a majority vote, and if that still ties, a random choice (the "Parity" lines).

| Method | Accuracy |
|---|---|
| SIFT + kNN | **0.6506** |
| SIFT + BF | 0.6024 |
| ORB + BF | 0.4578 |
| ORB + kNN | 0.4578 |

**Important baseline:** the test set has 15 BCU, 27 BVD_COPOU and 41 UAIC images. A classifier that always says "UAIC" already gets 41 / 83 = **0.494**. So:
- SIFT + kNN is clearly better than the baseline.
- SIFT + BF is only a little better: it predicts UAIC for 71 of the 83 images (confusion matrix, column 3).
- ORB is **below** the baseline.

**Why BF is biased towards UAIC (inference):**
1. UAIC has the most train images (200 of 400), so it has the most chances to contain the image with the top match count.
2. Cross check has no quality threshold, so the match count mostly measures "how many keypoints/how much texture", not "same place". The ratio test removes these random matches, which is why kNN does much better on BCU (11/15 correct vs 3/15).

**Why SIFT beats ORB here (inference):** the photos of the same place are taken from different distances and viewpoints. SIFT is scale-invariant by construction (continuous scale space). ORB only handles scale through a fixed pyramid (8 levels, factor 1.2), and its 256-bit binary descriptor carries less information than SIFT's 128 floats.

## 5. Things the professor might ask

- *Why can't you match Harris keypoints?* There is no descriptor; Harris only says where the points are.
- *Why Hamming distance for ORB?* The descriptor is a bit string; the number of differing bits is the natural distance.
- *What does the ratio test do?* It keeps a match only if the best candidate is clearly better than the second, which removes ambiguous matches.
- *Why are 90° rotations easy?* There is no interpolation and nothing is cropped on a square image; it is the same pixels in a different place.
- *Is 60% accuracy good?* Compare it with the 49% "always UAIC" baseline. Only SIFT + kNN is a clear improvement.
