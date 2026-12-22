import os
import numpy as np
import cv2
import tifffile as tiff
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ---------------------------
# CONFIGURATION
# ---------------------------
REG_NAME   = "ihc_rot_raman_fixed_registration_cv2.npz"

SAMPLE_PATH = r"../Analysis_Code_And_Data/data/ihc_ti_3_mad023-632_#2"
MOSAIC_NAME = "brightfield_mosaic_crop.tif"   # big image (after IHC)
RAMAN_NAME  = r"ti_3_mad023-632_#2_confocal_raman_img.pickle"

MOSAIC_TIF = os.path.join(SAMPLE_PATH, MOSAIC_NAME)
RAMAN_PATH = os.path.join(SAMPLE_PATH, RAMAN_NAME)
REG_NPZ    = os.path.join(SAMPLE_PATH, REG_NAME)

OUT_TIFF = os.path.join(SAMPLE_PATH, "confronto_raman_ihc.tiff")
OUT_PNG  = os.path.join(SAMPLE_PATH, "confronto_raman_ihc.png")

# ---------------------------
# HELPER FUNCTIONS
# ---------------------------
def load_raman(path: str):
    p = str(path).lower()
    if p.endswith(".pickle") or p.endswith(".pkl"):
        return pd.read_pickle(path)
    return tiff.imread(path)

def raman_hw(arr: np.ndarray):
    if arr.ndim < 2:
        raise ValueError("Raman array must have at least 2 dimensions.")
    return int(arr.shape[0]), int(arr.shape[1])

def rotate_scale_image_keep_all(img: np.ndarray, angle_deg: float, scale: float = 1.0):
    """
    Rotate + isotropically scale image while keeping all content by expanding canvas.
    Preserve the original dtype to reduce memory use for high-resolution images.
    """
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)

    a = abs(M[0, 0])
    b = abs(M[0, 1])

    new_w = int(np.ceil(h * b + w * a))
    new_h = int(np.ceil(h * a + w * b))

    M[0, 2] += (new_w / 2) - cx
    M[1, 2] += (new_h / 2) - cy

    if img.ndim == 2:
        border_value = 0
    else:
        border_value = tuple([0] * img.shape[2])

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
# 1) LOAD DATA AND REGISTRATION
# ---------------------------
reg = np.load(REG_NPZ, allow_pickle=True)
ds_factor  = float(reg["downsample_factor"])
angle_deg  = float(reg["best_angle_deg"])
best_scale = float(reg["best_scale"]) if "best_scale" in reg else 1.0
x0         = int(reg["x0"])
y0         = int(reg["y0"])

mosaic = tiff.imread(MOSAIC_TIF)
raman  = load_raman(RAMAN_PATH)
H_r, W_r = raman_hw(np.asarray(raman))

# ---------------------------
# 2) HIGH-RESOLUTION TRANSFORMATION AND CROP (NO DOWNSAMPLING)
# ---------------------------
print("Rotating the high-resolution image (this may require substantial memory)...")
# Rotate the native image without converting to float32 to save memory
mosaic_hr_rot, M_rot = rotate_scale_image_keep_all(mosaic, angle_deg=angle_deg, scale=best_scale)

# Calculate the equivalent high-resolution coordinates
hr_x0 = int(x0 * ds_factor)
hr_y0 = int(y0 * ds_factor)
hr_W  = int(W_r * ds_factor)
hr_H  = int(H_r * ds_factor)

# Crop the high-resolution patch
if mosaic_hr_rot.ndim == 2:
    patch_hr = mosaic_hr_rot[hr_y0:hr_y0 + hr_H, hr_x0:hr_x0 + hr_W]
else:
    patch_hr = mosaic_hr_rot[hr_y0:hr_y0 + hr_H, hr_x0:hr_x0 + hr_W, :]

# Use the patch in its existing color channel order
patch_hr_rgb = patch_hr

# ---------------------------
# 3) EXTRACT THE RAMAN BAND (~1450 cm-1)
# ---------------------------
# Indices 675:685 select the Raman band used for this example
# Check the calibration and adjust the indices when needed
raman_1450 = raman[:, :, 675:685].sum(axis=2)

vmin_r = np.percentile(raman_1450, 10)
vmax_r = np.percentile(raman_1450, 99.9)

# ---------------------------
# 4) CREATE MATPLOTLIB PANELS AND SCALE BARS
# ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=600)
ax1, ax2 = axes

# --- PANEL 1: RAMAN ---
ax1.imshow(raman_1450, cmap="afmhot", vmin=vmin_r, vmax=vmax_r, interpolation='nearest')
ax1.set_title("Raman (~1450 cm$^{-1}$)", fontsize=14, pad=10)
ax1.axis('off')

# Scale bar Raman: 100 um = 50 pixel (1px = 2um)
bar_len_raman = 50
bar_h_raman = H_r * 0.015 # Scale bar thickness is 1.5% of the image height
rect_r = patches.Rectangle(
    (W_r - bar_len_raman - (W_r * 0.05), H_r - (H_r * 0.05)), # x and y position at the bottom right
    bar_len_raman, bar_h_raman, linewidth=0, edgecolor='none', facecolor='white'
)
ax1.add_patch(rect_r)
# Optional scale bar label


# --- PANEL 2: IHC STAINING (high resolution) ---
ax2.imshow(patch_hr_rgb, interpolation='nearest')
ax2.set_title("IHC Brightfield (High Resolution)", fontsize=14, pad=10)
ax2.axis('off')

# Scale bar IHC: 100 um = 200 pixel (1px = 0.5um)
bar_len_bf = 200
bar_h_bf = hr_H * 0.015
rect_bf = patches.Rectangle(
    (hr_W - bar_len_bf - (hr_W * 0.05), hr_H - (hr_H * 0.05)),
    bar_len_bf, bar_h_bf, linewidth=0, edgecolor='none', facecolor='black' # Use 'white' for a dark background
)
ax2.add_patch(rect_bf)

# Adjust layout
plt.tight_layout()

# ---------------------------
# 5) SAVE FIGURE
# ---------------------------
plt.savefig(OUT_TIFF, dpi=600, bbox_inches='tight', format='tiff')
plt.savefig(OUT_PNG,  dpi=600, bbox_inches='tight', format='png')
print(f"Images saved to: \n- {OUT_TIFF}\n- {OUT_PNG}")

plt.show()