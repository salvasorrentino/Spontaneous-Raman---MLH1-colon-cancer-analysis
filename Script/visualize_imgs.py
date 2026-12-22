import os
import numpy as np
import cv2
import tifffile as tiff
import pandas as pd

# ---------------------------
# CONFIG
# ---------------------------
REG_NAME   = "ihc_rot_raman_fixed_registration_cv2.npz"

SAMPLE_PATH = r"../Analysis_Code_And_Data/data/ihc_colon_m1260614A_#3"
MOSAIC_NAME = "brightfield_mosaic_crop.tif"   # big image (after IHC)
RAMAN_NAME  = r"m1260614A_#3_confocal_raman_img.pickle"

MOSAIC_TIF = os.path.join(SAMPLE_PATH, MOSAIC_NAME)
RAMAN_PATH = os.path.join(SAMPLE_PATH, RAMAN_NAME)
REG_NPZ    = os.path.join(SAMPLE_PATH, REG_NAME)

OUT_TIF = os.path.join(SAMPLE_PATH, "mosaic_color_patch_matching_raman.tif")


def load_raman(path: str):
    p = str(path).lower()
    if p.endswith(".pickle") or p.endswith(".pkl"):
        return pd.read_pickle(path)
    return tiff.imread(path)


def raman_hw(arr: np.ndarray):
    """
    Estrae (H, W) per croppare:
    - se 2D: (H,W)
    - se 3D: assume (H,W,C) o (H,W,nW) e prende i primi due
    """
    if arr.ndim < 2:
        raise ValueError("Raman array must have at least 2 dimensions.")
    return int(arr.shape[0]), int(arr.shape[1])


def resize_by_factor(img: np.ndarray, factor: float) -> np.ndarray:
    h, w = img.shape[:2]
    new_w = max(1, int(round(w * factor)))
    new_h = max(1, int(round(h * factor)))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def rotate_scale_image_keep_all(img: np.ndarray, angle_deg: float, scale: float = 1.0):
    """
    Rotate + isotropically scale image while keeping all content by expanding canvas.
    Works for grayscale or multi-channel images.
    Returns transformed image and 2x3 affine matrix mapping original coords -> transformed coords.
    """
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)

    a = abs(M[0, 0])  # scale * cos(theta)
    b = abs(M[0, 1])  # scale * sin(theta)

    new_w = int(np.ceil(h * b + w * a))
    new_h = int(np.ceil(h * a + w * b))

    M[0, 2] += (new_w / 2) - cx
    M[1, 2] += (new_h / 2) - cy

    if img.ndim == 2:
        border_value = 0.0
    else:
        border_value = tuple([0.0] * img.shape[2])

    out = cv2.warpAffine(
        img,
        M.astype(np.float32),
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value
    )
    return out, M.astype(np.float32)

# ---------------------------
# 1) Load registration params
# ---------------------------
reg = np.load(REG_NPZ, allow_pickle=True)
ds_factor  = float(reg["downsample_factor"])
angle_deg  = float(reg["best_angle_deg"])
best_scale = float(reg["best_scale"]) if "best_scale" in reg else 1.0
x0         = int(reg["x0"])
y0         = int(reg["y0"])

print("Loaded registration:")
print(f"  ds_factor  = {ds_factor}")
print(f"  angle_deg  = {angle_deg}")
print(f"  best_scale = {best_scale}")
print(f"  x0, y0     = ({x0}, {y0})")

# ---------------------------
# 2) Load images
# ---------------------------
mosaic = tiff.imread(MOSAIC_TIF)
raman  = load_raman(RAMAN_PATH)

H_r, W_r = raman_hw(np.asarray(raman))
orig_dtype = mosaic.dtype

# ---------------------------
# 3) Rescale mosaic to Raman sampling
# ---------------------------
mosaic_f = mosaic.astype(np.float32, copy=False)
mosaic_ds = resize_by_factor(mosaic_f, factor=1.0 / ds_factor).astype(np.float32)

print(f"mosaic original shape: {mosaic.shape}")
print(f"mosaic_ds shape:       {mosaic_ds.shape}")
print(f"raman crop shape:      {(H_r, W_r)}")

# ---------------------------
# 4) Apply SAME rotate+scale geometry as registration
# ---------------------------
mosaic_ds_rot, M_rot = rotate_scale_image_keep_all(
    mosaic_ds,
    angle_deg=angle_deg,
    scale=best_scale
)
mosaic_ds_rot = mosaic_ds_rot.astype(np.float32, copy=False)

print(f"mosaic_ds_rot shape:   {mosaic_ds_rot.shape}")

# ---------------------------
# 5) Crop patch matching Raman size
# ---------------------------
if mosaic_ds_rot.ndim == 2:
    patch = mosaic_ds_rot[y0:y0 + H_r, x0:x0 + W_r]
else:
    patch = mosaic_ds_rot[y0:y0 + H_r, x0:x0 + W_r, :]

if patch.shape[0] != H_r or patch.shape[1] != W_r:
    raise RuntimeError(
        f"Crop fuori bounds o mismatch shape. "
        f"Got {patch.shape[:2]} vs Raman {(H_r, W_r)}. "
        f"Check x0, y0, angle_deg, best_scale, ds_factor."
    )

print(f"patch shape:           {patch.shape}")

# ---------------------------
# 6) Cast back to original dtype and save
# ---------------------------
if np.issubdtype(orig_dtype, np.integer):
    info = np.iinfo(orig_dtype)
    patch_to_save = np.clip(patch, info.min, info.max).astype(orig_dtype)
else:
    patch_to_save = patch.astype(orig_dtype, copy=False)

# tiff.imwrite(OUT_TIF, patch_to_save)
# print(f"Saved: {OUT_TIF}")

import matplotlib.pyplot as plt
import cv2
gray_img = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

plt.figure()
vmin2 = np.percentile(gray_img, 10)
vmax2 = np.percentile(gray_img, 99.9)
plt.imshow(cv2.resize(gray_img[:, :], (patch.shape[0], patch.shape[1])), vmin=vmin2, vmax=vmax2, alpha=1)
plt.show()

patch = cv2.cvtColor(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), cv2.COLOR_BGR2RGB)
plt.figure()
plt.imshow(patch.astype(int))
plt.show()
# plt.savefig(os.path.join(os.getcwd(), "ihc_registered.png"), dpi=600, bbox_inches='tight')

plt.figure()
vmin2 = np.percentile(raman[:, :, 224:228].sum(axis=2), 10)
vmax2 = np.percentile(raman[:, :, 224:228].sum(axis=2), 99.9)
plt.imshow(raman[:, :, 224:228].sum(axis=2), vmin=vmin2, vmax=vmax2, alpha=1, cmap="afmhot")  # example Raman channel overlay
plt.show()

# cal_path = os.path.join(SAMPLE_PATH, 'arr_calibration202601.pickle')
# arr_cal = pd.read_pickle(cal_path)
# plt.figure()
# plt.plot(arr_cal[300:], raman[129, 199, :])
# plt.xlabel('Raman shift (cm-1)')
# plt.ylabel('Intensity (a.u.)')
# plt.show()

plt.figure()
plt.imshow(cv2.resize(gray_img[:, :], (patch.shape[0], patch.shape[1])), alpha=1, cmap="gray")
plt.imshow(raman[:, :, 224:228].sum(axis=2), alpha=0.75, cmap="inferno")  # example Raman channel overlay
plt.show()


plt.figure()
vmin2 = np.percentile(raman[:, :, 222:228].sum(axis=2), 50)
vmax2 = np.percentile(raman[:, :, 222:228].sum(axis=2), 99.95)
vmin1 = np.percentile(gray_img, 10)
vmax1 = np.percentile(gray_img, 99.99)
# plt.imshow(np.clip(gray_img, 0, 255), alpha=1, cmap="inferno", vmin=vmin1, vmax=vmax1)
plt.imshow(raman[:, :, 222:228].sum(axis=2), cmap="afmhot", vmin=vmin2, vmax=vmax2, alpha=1)  # example Raman channel overlay
plt.show()

plt.figure()
vmin2 = np.percentile(raman[:, :, 675:685].sum(axis=2), 10)
vmax2 = np.percentile(raman[:, :, 675:685].sum(axis=2), 99.99)
vmin1 = np.percentile(gray_img, 10)
vmax1 = np.percentile(gray_img, 99.99)
# plt.imshow(np.clip(gray_img, 0, 255), alpha=1, cmap="inferno", vmin=vmin1, vmax=vmax1)
plt.imshow(raman[:, :, 675:685].sum(axis=2), cmap="afmhot", vmin=vmin2, vmax=vmax2, alpha=1)  # example Raman channel overlay
plt.show()

plt.figure()
# arr_cal[675]
vmin2 = np.percentile(raman[:, :, 675:685].sum(axis=2), 10)
vmax2 = np.percentile(raman[:, :, 675:685].sum(axis=2), 99.9)
plt.imshow(raman[:, :, 675:685].sum(axis=2), cmap="afmhot", vmin=vmin2, vmax=vmax2, alpha=1)  # example Raman channel overlay
plt.show()

plt.figure()
vmin2 = np.percentile(raman[:, :, 836:856].sum(axis=2), 15)
vmax2 = np.percentile(raman[:, :, 836:856].sum(axis=2), 99.9)
plt.imshow(raman[:, :, 836:856].sum(axis=2), cmap="afmhot", vmin=vmin2, vmax=vmax2, alpha=1)  # example Raman channel overlay
plt.show()

import numpy as np
from scipy.ndimage import gaussian_filter

# 1. Collapse spectral bands to obtain a 2D map (mean or sum)
img_2d = np.mean(raman[:, :, 222:228], axis=2)

# 2. Estimate the illumination gradient; adjust sigma for image size
pseudo_flat = gaussian_filter(img_2d, sigma=30)

# 3. Correct the 2D map using the gradient while preserving mean intensity
img_corrected = (img_2d / pseudo_flat) * np.mean(img_2d)

# Optional: correct the 3D cube while keeping bands separate
# raman_corrected = (raman[:, :, 222:228] / pseudo_flat[..., np.newaxis]) * np.mean(img_2d)

plt.figure()
# vmin2 = np.percentile(raman[:, :, 836:856].sum(axis=2), 50)
# vmax2 = np.percentile(raman[:, :, 836:856].sum(axis=2), 90)
vmin1 = np.percentile(img_corrected, 45)
vmax1 = np.percentile(img_corrected, 97)
plt.imshow(img_corrected, cmap="Blues", vmin=vmin1, vmax=vmax1, alpha=1)  # example Raman channel overlay
vmin1 = np.percentile(gray_img, 10)
vmax1 = np.percentile(gray_img, 99.9)
plt.imshow(np.clip(gray_img, 0, 255), alpha=0.2, cmap="Reds", vmin=vmin1, vmax=vmax1)
# plt.imshow(raman[:, :, 836:856].sum(axis=2), cmap="Reds", vmin=vmin2, vmax=vmax2, alpha=0.5)  # example Raman channel overlay
# vmin3 = np.percentile(raman[:, :, 222:228].sum(axis=2), 85)
# vmax3 = np.percentile(raman[:, :, 222:228].sum(axis=2), 95)
# plt.imshow(raman[:, :, 222:228].sum(axis=2), cmap="Greens", vmin=vmin3, vmax=vmax3, alpha=0.5)  # example Raman channel overlay
plt.show()
# plt.savefig(os.path.join(os.getcwd(), "mask_fig_1.png"), dpi=600, bbox_inches='tight')



R = raman[:, :, 222:228].sum(axis=2)
G = raman[:, :, 675:685].sum(axis=2)
B = raman[:, :, 836:856].sum(axis=2)

def normalize(matrix):
    """Normalize the matrix to [0, 1] for RGB color encoding."""
    return (matrix - np.min(matrix)) / (np.max(matrix) - np.min(matrix))

R_norm = normalize(R)
G_norm = normalize(G)
B_norm = normalize(B)

# ==========================================
# 4. Create and display the false-color image
# ==========================================
# Stack the three 2D maps to create an RGB array (x, y, 3)
rgb_image = np.dstack((R_norm, G_norm, B_norm))

plt.figure()
# Use nearest-neighbor interpolation to preserve the original pixels
plt.imshow(rgb_image, interpolation='nearest')
plt.title("Immagine False Color Raman\n(R=785 cm$^{-1}$, G=1445 cm$^{-1}$, B=1650 cm$^{-1}$)")
plt.axis('off') # Hide axes to highlight the image
plt.show()



POSITIVE_FILE_NAME = r"masks/brightfield_mosaic_crop/annotation_1__pos_instances_tiff.tif"   # big image (after IHC)
NEGATIVE_FILE_NAME = r"masks/brightfield_mosaic_crop/annotation_1__neg_instances_tiff.tif"

# cwd = os.getcwd()
POSITIVE_FILE_PATH = os.path.join(SAMPLE_PATH, POSITIVE_FILE_NAME)
NEGATIVE_FILE_PATH = os.path.join(SAMPLE_PATH, NEGATIVE_FILE_NAME)

def load_tiff(file_path):
    """
    Load a TIFF file and return it as a numpy array.

    Args:
        file_path: Path to the TIFF file

    Returns:
        numpy.ndarray: The loaded image data

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be read as TIFF
    """
    try:
        img = tiff.imread(file_path)
        return img
    except FileNotFoundError:
        raise FileNotFoundError(f"TIFF file not found: {file_path}")
    except Exception as e:
        raise ValueError(f"Error reading TIFF file {file_path}: {str(e)}")

mosaic_positive = load_tiff(POSITIVE_FILE_PATH)

mosaic_negative = load_tiff(NEGATIVE_FILE_PATH)

mosaic_bin_p = (mosaic_positive > 0).astype(np.uint8) * 255
mosaic_bin_n = (mosaic_negative > 0).astype(np.uint8) * 255

ds_factor2 = 1
segmentation_pos_ds = resize_by_factor(mosaic_bin_p, factor=1.0 / ds_factor2).astype(np.float32)
segmentation_neg_ds = resize_by_factor(mosaic_bin_n, factor=1.0 / ds_factor2).astype(np.float32)


# ---------------------------
# 4) Apply SAME rotate+scale geometry as registration
# ---------------------------
seg_pos_ds_rot, M_rot = rotate_scale_image_keep_all(
    segmentation_pos_ds,
    angle_deg=angle_deg,
    scale=best_scale
)
seg_pos_ds_rot = seg_pos_ds_rot.astype(np.float32, copy=False)

seg_neg_ds_rot, _ = rotate_scale_image_keep_all(segmentation_neg_ds, angle_deg=angle_deg, scale=best_scale)
seg_neg_ds_rot = seg_neg_ds_rot.astype(np.float32, copy=False)

print(f"segmentation_ds_rot shape:   {seg_neg_ds_rot.shape}")

# ---------------------------
# 5) Crop patch matching Raman size
# ---------------------------
if seg_pos_ds_rot.ndim == 2:
    patch_pos = seg_pos_ds_rot[int(ds_factor*y0):int(ds_factor*y0 + ds_factor * H_r), int(ds_factor*x0):int(ds_factor*x0 + ds_factor * W_r)]
    patch_neg = seg_neg_ds_rot[int(ds_factor*y0):int(ds_factor*y0 + ds_factor * H_r), int(ds_factor*x0):int(ds_factor*x0 + ds_factor * W_r)]


# Get the image dimensions
h, w = patch_pos.shape

# Create a black RGB image (0, 0, 0)
rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)

# Assign masks to their corresponding channels
# Channel 0 = red
rgb_mask[:, :, 0] = (patch_pos > 0).astype(np.uint8) * 255
# Channel 2 = blue
rgb_mask[:, :, 2] = (patch_neg > 0).astype(np.uint8) * 255

plt.figure(figsize=(8, 8))
plt.imshow(rgb_mask)
plt.axis('off') # Hide axes
plt.show()

plt.savefig(os.path.join(os.getcwd(), "mask_fig_1.png"), dpi=600, bbox_inches='tight')
