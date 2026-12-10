# Exercise 3: Pixelwise operations — study notes and worked solutions

Run the cells from top to bottom. Each numbered exercise includes a task summary, the main idea, and a worked solution written for these notes.

Exercises 1–18 follow the exercise material in this repository: [original tasks](../readme.md). The [course page](https://dtuimageanalysisorg.github.io/DTUImageAnalysis/ex3-PixelwiseOperations/ex3-pw_ops/) also includes four exam questions, covered at the end. These are study solutions, not a verbatim copy of the official solutions.

### Contents

- **1–2:** Images, histograms, and intensity range
- **3–4:** Pixel types and conversions
- **5–6:** Linear contrast stretching
- **7–8:** Gamma mapping
- **9–12:** Thresholds, Otsu, and silhouettes
- **13–15:** RGB and HSV sign detection
- **16–18:** Live video processing
- **Exam practice:** Pipelines and missing-data notes
- **Quick reference:** Key formulas and common mistakes

### Setup and names

| Name | Meaning |
|---|---|
| `io` | scikit-image image input/output |
| `np` | NumPy: arrays and calculations |
| `plt` | Matplotlib: plots and image display |
| `color` | Color-space conversions |
| `uint8` / unsigned byte | Integers from 0 to 255 |
| float image here | Pixel intensities from 0 to 1 |
| mask | An array marking selected pixels |

Choose your **imageanalysis** Python kernel. Camera examples are opt-in, so Run All does not start the camera.

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color
from skimage.util import img_as_float, img_as_ubyte
from skimage.filters import threshold_otsu

# Find the images from the notebook folder, exercise folder, or project root.
candidates = [Path.cwd(), *Path.cwd().parents]
relative_dirs = [Path('.'), Path('data'), Path('exercises/ex3-PixelwiseOperations/data')]
data_dir = next((base / rel for base in candidates for rel in relative_dirs
                 if (base / rel / 'vertebra.png').is_file()), None)
if data_dir is None:
    raise FileNotFoundError('Open this notebook within the DTUImageAnalysis project.')
print('Image folder:', data_dir)

def show_images(images, titles):
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 4), squeeze=False)
    for ax, image, title in zip(axes.ravel(), images, titles):
        if image.ndim == 2:
            upper = 1 if image.dtype == bool or np.issubdtype(image.dtype, np.floating) else 255
            ax.imshow(image, cmap='gray', vmin=0, vmax=upper)
        else:
            ax.imshow(image)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.show()
```

## Exercise 1 — Inspect an image and its histogram

**Task:** Load vertebra.png, plot its histogram, and consider whether intensity alone can identify bone.

**What to remember:** A histogram counts pixels at each intensity. Two peaks can suggest two groups, but do not prove that those groups are bone and background.

**Solution:**

```python
im_org = io.imread(data_dir / 'vertebra.png')
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(im_org, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Vertebra image')
axes[1].hist(im_org.ravel(), bins=np.arange(257))
axes[1].set(xlabel='Pixel intensity', ylabel='Pixel count', title='Intensity histogram')
plt.tight_layout()
plt.show()
```

**Interpretation:** Look for two dominant intensity groups. Bone and other tissues can share intensities, so even a histogram with two main peaks does not ensure a clean bone mask. A threshold may separate the person from the surrounding background more effectively.

## Exercise 2 — Check the intensity range

**Task:** Find the smallest and largest values and assess whether contrast can be improved.

**What to remember:** Changing the display limits changes how the image looks on screen; it does not change the stored pixel values.

**Solution:**

```python
min_val, max_val = im_org.min(), im_org.max()
print(f'Min: {min_val}; max: {max_val}; dtype: {im_org.dtype}')
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, low, high, title in zip(axes, [0, min_val], [255, max_val],
                               ['Full 0–255 display', 'Display fitted to image range']):
    ax.imshow(im_org, cmap='gray', vmin=low, vmax=high)
    ax.set_title(title)
    ax.axis('off')
plt.show()
print('Uses both endpoints:', min_val == 0 and max_val == 255)
```

## Exercise 3 — Convert bytes to floats

**Task:** Convert the image to float, inspect its range, and check the scaling.

**What to remember:** For uint8 input, img_as_float divides by 255. The intensity information stays the same; its numerical scale changes.

**Solution:**

```python
im_float = img_as_float(im_org)
print('Original range:', im_org.min(), im_org.max())
print('Float range:', im_float.min(), im_float.max())
print('Matches original / 255:', np.allclose(im_float, im_org / 255.0))
```

## Exercise 4 — Convert floats back to bytes

**Task:** Convert the float image back to unsigned bytes and compare it with the original.

**What to remember:** img_as_ubyte scales 0–1 to 0–255 and rounds. This round trip recovers the original uint8 image; arbitrary float values can lose precision.

**Solution:**

```python
im_ubyte = img_as_ubyte(im_float)
print('Byte range:', im_ubyte.min(), im_ubyte.max())
print('Exact round-trip match:', np.array_equal(im_org, im_ubyte))
```

## Exercise 5 — Implement histogram stretching

**Task:** Write a function that maps the current minimum to 0 and maximum to 255.

**What to remember:** Normalize using (pixel − minimum) / (maximum − minimum), then convert to bytes. A constant image needs special handling because its range is zero.

**Solution:**

```python
def histogram_stretch(img_in):
    values = img_as_float(img_in)
    low, high = values.min(), values.max()
    if high == low:
        # No intensity differences to stretch: choose an all-black result.
        return np.zeros(values.shape, dtype=np.uint8)
    normalized = (values - low) / (high - low)
    return img_as_ubyte(np.clip(normalized, 0, 1))
```

## Exercise 6 — Compare before and after stretching

**Task:** Apply stretching to vertebra.png and compare the images.

**What to remember:** Stretching expands the used intensity range. It can make differences easier to see, but it does not add anatomical information.

**Solution:**

```python
im_stretched = histogram_stretch(im_org)
show_images([im_org, im_stretched], ['Original', 'Histogram stretched'])
print('New range:', im_stretched.min(), im_stretched.max())
```

## Exercise 7 — Implement gamma mapping

**Task:** Convert to float, raise pixel intensities to gamma, and return a byte image.

**What to remember:** Use g = f**gamma with f in [0, 1]. This changes the distribution of intensities nonlinearly.

**Solution:**

```python
def gamma_map(img_in, gamma):
    if gamma <= 0:
        raise ValueError('Use a positive gamma.')
    values = img_as_float(img_in)
    return img_as_ubyte(np.power(values, gamma))
```

## Exercise 8 — Compare gamma values

**Task:** Try gamma = 0.5 and gamma = 2 and compare with the original.

**What to remember:** For this formula, gamma below 1 brightens intermediate intensities; gamma above 1 darkens them. Gamma = 1 leaves the image unchanged.

**Solution:**

```python
show_images([im_org, gamma_map(im_org, 0.5), gamma_map(im_org, 2.0)],
            ['Original', 'Gamma = 0.5: brighter', 'Gamma = 2: darker'])
```

## Exercise 9 — Implement a threshold function

**Task:** Produce a byte image with background 0 and selected pixels 255.

**What to remember:** A comparison produces True/False. img_as_ubyte turns those into 255/0. The threshold must use the same intensity scale as the input.

**Solution:**

```python
def threshold_image(img_in, thres):
    # Intended here for grayscale uint8 input and a threshold on the 0–255 scale.
    return img_as_ubyte(img_in > thres)
```

## Exercise 10 — Try manual thresholds

**Task:** Compare several thresholds and assess person/background separation.

**What to remember:** With a greater-than comparison, increasing the threshold selects fewer pixels. A single threshold usually cannot isolate all bone from other tissues.

**Solution:**

```python
thresholds = [80, 110, 140]
show_images([im_org] + [threshold_image(im_org, t) for t in thresholds],
            ['Original'] + [f'Threshold > {t}' for t in thresholds])
manual_threshold = 110
print('Adjust manual_threshold after inspecting the masks.')
```

## Exercise 11 — Use Otsu automatically

**Task:** Compute an Otsu threshold and compare it with your manual choice.

**What to remember:** Otsu chooses a split that minimizes weighted within-class variance. It groups intensities; it does not understand which pixels are bone.

**Solution:**

```python
otsu_threshold = threshold_otsu(im_org)
print(f'Manual: {manual_threshold}; Otsu: {otsu_threshold}')
show_images([threshold_image(im_org, manual_threshold),
             threshold_image(im_org, otsu_threshold)],
            ['Manual threshold', 'Otsu threshold'])
```

## Exercise 12 — Create a silhouette

**Task:** Use the supplied dark-background photo, convert it to grayscale, and threshold it.

**What to remember:** A dark background helps intensity separate subject from background. Shadows and bright background objects can still cause errors.

**Solution:**

```python
portrait = io.imread(data_dir / 'dark_background.png')
if portrait.ndim == 3:
    portrait_rgb = color.rgba2rgb(portrait) if portrait.shape[-1] == 4 else portrait
    portrait_gray = img_as_ubyte(color.rgb2gray(portrait_rgb))
else:
    portrait_gray = img_as_ubyte(portrait)
silhouette_threshold = 5  # Starting point; tune while viewing the result.
silhouette = threshold_image(portrait_gray, silhouette_threshold)
show_images([portrait_gray, silhouette], ['Grayscale', 'Silhouette'])
```

## Exercise 13 — Detect blue signs in RGB

**Task:** Write a function that marks pixels matching the blue sign in DTUSigns2.jpg.

**What to remember:** Each pixel must satisfy every channel condition. Use & for elementwise AND, and put each comparison in parentheses.

**Solution:**

```python
signs = io.imread(data_dir / 'DTUSigns2.jpg')

def detect_dtu_signs(img_in):
    r, g, b = np.moveaxis(img_in, -1, 0)
    selected = (r < 10) & (g > 85) & (g < 105) & (b > 180) & (b < 200)
    return img_as_ubyte(selected)

show_images([signs, detect_dtu_signs(signs)], ['Signs', 'Blue RGB mask'])
```

## Exercise 14 — Add red sign detection

**Task:** Extend the detector with a color argument and inspect representative pixel colors.

**What to remember:** RGB thresholds depend on lighting and the image. These are example bounds to inspect and adjust, rather than universal sign colors.

**Solution:**

```python
def detect_dtu_signs(img_in, sign='blue'):
    r, g, b = np.moveaxis(img_in, -1, 0)
    if sign == 'blue':
        selected = (r < 10) & (g > 85) & (g < 105) & (b > 180) & (b < 200)
    elif sign == 'red':
        selected = (r > 160) & (r < 180) & (g > 50) & (g < 80) & (b > 50) & (b < 80)
    else:
        raise ValueError("Choose 'red' or 'blue'.")
    return img_as_ubyte(selected)

show_images([signs, detect_dtu_signs(signs, 'blue'), detect_dtu_signs(signs, 'red')],
            ['Original', 'Blue RGB mask', 'Red RGB mask'])
# To inspect a chosen pixel: print(signs[row, column])
# An interactive Matplotlib backend can also display pixel values on hover.
```

## Exercise 15 — Detect signs in HSV

**Task:** Display HSV channels and implement masks for red and blue.

**What to remember:** H is hue (color), S is saturation (color strength), and V is value (brightness). Red wraps around hue 0/1. Saturation helps reject gray or white pixels. HSV and HSI are different color spaces.

**Solution:**

```python
hsv = color.rgb2hsv(signs)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(signs)
axes[0].set_title('RGB')
for ax, channel, title in zip(axes[1:], range(3), ['Hue', 'Saturation', 'Value']):
    ax.imshow(hsv[..., channel], cmap='hsv' if channel == 0 else 'gray', vmin=0, vmax=1)
    ax.set_title(title)
for ax in axes:
    ax.axis('off')
plt.show()

def detect_signs_hsv(img_in, sign='blue'):
    h, s, v = np.moveaxis(color.rgb2hsv(img_in), -1, 0)
    # Broad starting ranges: tune to the image and illumination.
    if sign == 'blue':
        hue_match = (h > 0.50) & (h < 0.70)
    elif sign == 'red':
        hue_match = (h < 0.06) | (h > 0.90)
    else:
        raise ValueError("Choose 'red' or 'blue'.")
    return img_as_ubyte(hue_match & (s > 0.45) & (v > 0.15))

show_images([detect_signs_hsv(signs, 'blue'), detect_signs_hsv(signs, 'red')],
            ['Blue HSV mask', 'Red HSV mask'])
```

### Camera exercises: shared runner

The following helper reads camera frames and sends each RGB image to a processing function. OpenCV supplies **BGR**, so we convert before processing and convert color results back for display. Binary results stay two-dimensional.

This is an alternative implementation of the supplied video program. It displays input, grayscale, and processed frames, reports FPS, and releases the camera even if processing raises an error. For grayscale byte inversion use `255 - image`; for normalized floats use `1 - image`.

Only change `RUN_CAMERA` to `True` when you want to run a camera cell. Press **q inside an OpenCV window** to stop, then set it back to `False`.

```python
RUN_CAMERA = False

def run_camera(processor, camera_index=0):
    import cv2
    import time

    capture = cv2.VideoCapture(camera_index)
    try:
        if not capture.isOpened():
            raise RuntimeError('Camera unavailable. Check the index and camera access.')
        previous = time.perf_counter()
        fps = 0.0
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = processor(frame_rgb)
            display = cv2.cvtColor(result, cv2.COLOR_RGB2BGR) if result.ndim == 3 else result
            now = time.perf_counter()
            elapsed = now - previous
            previous = now
            fps = 0.95 * fps + 0.05 / max(elapsed, 1e-9)
            cv2.putText(frame_bgr, f'FPS: {fps:.1f}', (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow('Input', frame_bgr)
            cv2.imshow('Grayscale', img_as_ubyte(color.rgb2gray(frame_rgb)))
            cv2.imshow('Processed', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
```

## Exercise 16 — Run live inversion

**Task:** Run the camera program and check the inverted grayscale image.

**What to remember:** Inversion swaps bright and dark: normalized output = 1 − input. FPS measures how many frames are processed per second.

**Solution:**

```python
def invert_camera_frame(frame_rgb):
    gray = color.rgb2gray(frame_rgb)
    return img_as_ubyte(1.0 - gray)

# Preview on a still image without accessing the camera.
show_images([signs, invert_camera_frame(signs)], ['Input', 'Inverted grayscale'])
if RUN_CAMERA:
    run_camera(invert_camera_frame)
```

## Exercise 17 — Change grayscale video processing

**Task:** Replace inversion with gamma mapping, thresholding, or a combination.

**What to remember:** The same pixel operations work frame by frame. Automatic thresholds can vary between frames when the scene changes.

**Solution:**

```python
def segment_camera_frame(frame_rgb):
    gray = color.rgb2gray(frame_rgb)  # Float values in [0, 1].
    mapped = np.power(gray, 2.0)
    threshold = threshold_otsu(mapped)
    return img_as_ubyte(mapped > threshold)

show_images([signs, segment_camera_frame(signs)], ['Input', 'Gamma + Otsu'])
if RUN_CAMERA:
    run_camera(segment_camera_frame)
```

## Exercise 18 — Detect signs in live video

**Task:** Apply RGB or HSV color thresholding to each camera frame and return a binary mask.

**What to remember:** A color mask selects matching colors, including unrelated objects. Lighting affects the result, and detecting a sign as an object needs more than color alone.

**Solution:**

```python
def signs_camera_frame(frame_rgb):
    red = detect_signs_hsv(frame_rgb, 'red')
    blue = detect_signs_hsv(frame_rgb, 'blue')
    return np.maximum(red, blue)  # Union of the two byte masks.

show_images([signs, signs_camera_frame(signs)], ['Input', 'Red or blue pixels'])
if RUN_CAMERA:
    run_camera(signs_camera_frame)
```

## Exam practice from the course page

The required exam images are absent locally. Numerical answers and figure choices cannot be verified here. Put the images in `data/` and run below.

### Exam 1 — Stretch sky_gray.png to 10–200; find its mean

**Solution:** Apply an affine intensity mapping, then average. Keep floating precision unless byte conversion is required.

### Exam 2 — Parking image: find Otsu’s threshold

**Solution:** Convert pixelwise.png to grayscale, stretch to 0.1–0.6, then compute Otsu.

### Exam 3 — Display the parking mask

**Solution:** Select transformed intensities above that threshold; compare the displayed mask with the exam figures.

### Exam 4 — TeaBag.png: identify the pipeline

**Solution method:** Compare candidate masks against the target figure. Without that figure, the intended choice is unverified. HSV V uses 0–1 here; 230 would require rescaling.

```python
def stretch_to(image, low, high):
    values = img_as_float(image)
    span = np.ptp(values)
    if span == 0:
        raise ValueError('Constant image')
    return low + (high - low) * (values - values.min()) / span

path = data_dir / 'sky_gray.png'
if path.exists():
    print(stretch_to(io.imread(path), 10, 200).mean())

path = data_dir / 'pixelwise.png'
if path.exists():
    parking = stretch_to(color.rgb2gray(io.imread(path)), 0.1, 0.6)
    threshold = threshold_otsu(parking)
    print(threshold)
    plt.imshow(parking > threshold, cmap='gray')
    plt.show()

path = data_dir / 'TeaBag.png'
if path.exists():
    tea = io.imread(path)
    gray = color.rgb2gray(tea)
    r, g, b = np.moveaxis(tea, -1, 0)
    show_images([gray > threshold_otsu(gray), color.rgb2hsv(tea)[..., 2] > 230/255,
                 (r < 100) & (g < 100) & (b > 100)],
                ['Grayscale + Otsu', 'V threshold', 'RGB threshold'])
```

## Quick reference

| Operation | Formula / code | Purpose |
|---|---|---|
| uint8 → float | `img_as_float(image)` | Scale 0–255 to 0–1 |
| float → uint8 | `img_as_ubyte(image)` | Scale 0–1 to 0–255 with rounding |
| Stretch to 0–1 | `(image - low) / (high - low)` | Expand the intensity range |
| General stretch | `a + (b-a) * (image-low)/(high-low)` | Map endpoints to a and b |
| Gamma | `float_image ** gamma` | Change intermediate intensities |
| Invert | `1 - float_image` | Swap dark and bright |
| Threshold | `image > threshold` | Select brighter pixels |
| Otsu | `threshold_otsu(image)` | Estimate an intensity split |
| RGB → HSV | `color.rgb2hsv(rgb_image)` | Separate hue, saturation, and value |

### Common mistakes

- **NameError:** Import names first and run the definition cells before calling functions.
- **File not found:** Relative paths start at the current working directory. The setup cell locates the supplied data.
- **Wrong threshold scale:** A byte threshold such as 110 corresponds to `110 / 255` on normalized float data.
- **Using `astype(float)`:** This changes storage type without normalizing 0–255 to 0–1.
- **Byte arithmetic:** Subtraction and multiplication can overflow. Convert to float before calculations that need a wider range.
- **Mask logic:** Use `&` and `|` with parentheses for arrays, rather than Python `and` / `or`.
- **Hiding built-ins:** Prefer `min_val` and `max_val` over variable names `min` and `max`.
- **Color order:** scikit-image uses RGB; OpenCV camera frames use BGR.
- **Display auto-scaling:** Use fixed display limits when comparing brightness or contrast.

### One-sentence takeaway

Pixelwise operations calculate each output pixel from the corresponding input pixel, changing its intensity or deciding whether it belongs to a selected group.
