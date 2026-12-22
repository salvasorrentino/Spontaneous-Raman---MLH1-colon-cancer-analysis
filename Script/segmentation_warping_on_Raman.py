import os
import numpy as np
import cv2
import tifffile as tiff
import pandas as pd

# ---------------------------
# CONFIG
# ---------------------------
REG_NAME   = "ihc_rot_raman_fixed_registration_cv2.npz"

SAMPLE_PATH = r"../Analysis_Code_And_Data/data/measurements_from_Sept2026/ihc_colon_d11526_#2"
SEGMENTATION_POS_NAME = r"masks/brightfield_mosaic_crop/annotation_1__pos_instances_tiff.tif"
SEGMENTATION_NEG_NAME = r"masks/brightfield_mosaic_crop/annotation_1__neg_instances_tiff.tif"
RAMAN_NAME  = r"d11526_#2_confocal_raman_img.pickle"

SEGMENTATION_NEG_TIF = os.path.join(SAMPLE_PATH, SEGMENTATION_NEG_NAME)
SEGMENTATION_POS_TIF = os.path.join(SAMPLE_PATH, SEGMENTATION_POS_NAME)
RAMAN_PATH = os.path.join(SAMPLE_PATH, RAMAN_NAME)
REG_NPZ = os.path.join(SAMPLE_PATH, REG_NAME)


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
    interp = cv2.INTER_NEAREST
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
        flags=cv2.INTER_NEAREST,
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
segmentation_pos = tiff.imread(SEGMENTATION_POS_TIF)
segmentation_neg = tiff.imread(SEGMENTATION_NEG_TIF)
raman  = load_raman(RAMAN_PATH)

H_r, W_r = raman_hw(np.asarray(raman))
orig_dtype_pos = segmentation_pos.dtype

# ---------------------------
# 3) Rescale mosaic to Raman sampling
# ---------------------------
segmentation_pos_f = segmentation_pos.astype(np.float32, copy=False)
segmentation_neg_f = segmentation_neg.astype(np.float32, copy=False)
segmentation_pos_ds = resize_by_factor(segmentation_pos_f, factor=1.0 / ds_factor).astype(np.float32)
segmentation_neg_ds = resize_by_factor(segmentation_neg_f, factor=1.0 / ds_factor).astype(np.float32)

print(f"segmentation original shape: {segmentation_pos.shape}")
print(f"segmentation_ds shape:       {segmentation_pos_ds.shape}")
print(f"raman crop shape:      {(H_r, W_r)}")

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
    patch_pos = seg_pos_ds_rot[y0:y0 + H_r, x0:x0 + W_r]
    patch_neg = seg_neg_ds_rot[y0:y0 + H_r, x0:x0 + W_r]
else:
    patch_pos = seg_pos_ds_rot[y0:y0 + H_r, x0:x0 + W_r, :]
    patch_neg = seg_neg_ds_rot[y0:y0 + H_r, x0:x0 + W_r, :]

if patch_pos.shape[0] != H_r or patch_pos.shape[1] != W_r:
    raise RuntimeError(
        f"Crop fuori bounds o mismatch shape. "
        f"Got {patch_pos.shape[:2]} vs Raman {(H_r, W_r)}. "
        f"Check x0, y0, angle_deg, best_scale, ds_factor."
    )

print(f"patch shape:  {patch_pos.shape}")

# ---------------------------
# 6) Cast back to original dtype and save
# ---------------------------
if np.issubdtype(orig_dtype_pos, np.integer):
    info = np.iinfo(orig_dtype_pos)
    patch_to_save_pos = np.clip(patch_pos, info.min, info.max).astype(orig_dtype_pos)
    patch_to_save_neg = np.clip(patch_neg, info.min, info.max).astype(orig_dtype_pos)
else:
    patch_to_save_pos = patch_pos.astype(orig_dtype_pos, copy=False)
    patch_to_save_neg = patch_neg.astype(orig_dtype_pos, copy=False)


## prepare data for unet
patch_to_save_neg_unet = np.where(patch_to_save_neg>0, 1, 0).astype(np.int64)
patch_to_save_pos_unet = np.where(patch_to_save_pos>0, 2, 0).astype(np.int64)
patch_to_save_all = patch_to_save_neg_unet + patch_to_save_pos_unet
pd.to_pickle(patch_to_save_all, os.path.join(SAMPLE_PATH, "label_unet.pickle"))

# tiff.imwrite(OUT_TIF, patch_to_save)
# print(f"Saved: {OUT_TIF}")

# Mask on Raman

dct_raman_mean = {}
for j in list(np.unique(patch_to_save_pos)):
    if j==0: continue
    mask = patch_to_save_pos==j
    dct_raman_mean[f"positive_brown_{j}"] = raman[mask].mean(axis=0)

for k in list(np.unique(patch_to_save_neg)):
    if k==0: continue
    mask = patch_to_save_neg==k
    dct_raman_mean[f"negative_hem_{k}"] = raman[mask].mean(axis=0)

dtf_raman_nuclei = pd.DataFrame(dct_raman_mean).T
dtf_raman_nuclei['origin'] = f"{SAMPLE_PATH.split('/')[-1]}"
dtf_raman_nuclei['target'] = [c.split("_")[0] for c in dtf_raman_nuclei.index]
dtf_raman_nuclei.reset_index(drop=True, inplace=True)

pd.to_pickle(dtf_raman_nuclei, os.path.join(SAMPLE_PATH, "dtf_raman_nuclei_mask.pickle"))
