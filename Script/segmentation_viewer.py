import os
import tifffile as tiff
import numpy as np
import matplotlib.pyplot as plt

SAMPLE_PATH = r"../Analysis_Code_And_Data/data/measurements_from_Sept2026/ihc_colon_d11526_#2"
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

plt.figure()
plt.imshow(mosaic_positive)
plt.show()

plt.figure()
plt.imshow(mosaic_negative)
plt.show()

img = load_tiff(os.path.join(SAMPLE_PATH, "brightfield_mosaic_crop.tif"))
mosaic_bin_p = (mosaic_positive > 0).astype(np.uint8) * 255
plt.figure()
plt.imshow(img, alpha=0.4)
plt.imshow(mosaic_bin_p, cmap="Reds", alpha=mosaic_bin_p/255)
plt.show()

mosaic_bin_n = (mosaic_negative > 0).astype(np.uint8) * 255
plt.figure()
plt.imshow(img, alpha=0.4)
plt.imshow(mosaic_bin_n, cmap="Blues", alpha=mosaic_bin_n/255)
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# Get the image dimensions
h, w = mosaic_positive.shape

# Create a black RGB image (0, 0, 0)
rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)

# Assign masks to their corresponding channels
# Channel 0 = red
rgb_mask[:, :, 0] = (mosaic_positive > 0).astype(np.uint8) * 255
# Channel 2 = blue
rgb_mask[:, :, 2] = (mosaic_negative > 0).astype(np.uint8) * 255

plt.figure(figsize=(8, 8))
plt.imshow(rgb_mask)
plt.axis('off') # Hide axes
plt.show()

plt.savefig(os.path.join(os.getcwd(), "mask_fig_1.png"), dpi=600, bbox_inches='tight')
