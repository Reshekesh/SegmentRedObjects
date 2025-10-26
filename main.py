#!/usr/bin/env python3
"""
Segment Red Objects using HSV thresholding without OpenCV.
Saves:
 - mask.png       (binary mask: white = detected red)
 - segmented.png  (original image with non-red pixels blacked out)
Usage:
    python main.py [input_filename]
If no filename given, uses 'input.jpg' in the same folder.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

def rgb_to_hsv_vectorized(rgb):
    """
    rgb: numpy array shape (H,W,3) with dtype uint8 [0..255]
    returns: hsv array shape (H,W,3) where
             H in degrees [0,360), S in [0,1], V in [0,1]
    """
    rgb = rgb.astype('float32') / 255.0
    r, g, b = rgb[...,0], rgb[...,1], rgb[...,2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    # Hue calculation
    h = np.zeros_like(mx, dtype='float32')

    # Avoid division by zero; where diff == 0 hue remains 0
    mask = diff != 0.0

    # Where max is r
    idx = (mx == r) & mask
    h[idx] = (60 * ((g[idx] - b[idx]) / diff[idx]) ) % 360

    # Where max is g
    idx = (mx == g) & mask
    h[idx] = (60 * ((b[idx] - r[idx]) / diff[idx]) + 120) % 360

    # Where max is b
    idx = (mx == b) & mask
    h[idx] = (60 * ((r[idx] - g[idx]) / diff[idx]) + 240) % 360

    # Saturation
    s = np.zeros_like(mx, dtype='float32')
    s[mx != 0] = diff[mx != 0] / mx[mx != 0]

    # Value
    v = mx

    hsv = np.stack([h, s, v], axis=-1)
    return hsv

def segment_red_hsv(hsv, lower_deg1=0, upper_deg1=10, lower_deg2=350, upper_deg2=360,
                    min_saturation=0.35, min_value=0.15):
    """
    Returns boolean mask where True = red pixel.
    Two hue ranges handle hue wrap-around near 0/360.
    """
    h = hsv[...,0]
    s = hsv[...,1]
    v = hsv[...,2]

    # first red slice (e.g., 0-10)
    mask1 = (h >= lower_deg1) & (h <= upper_deg1)
    # second red slice (e.g., 350-360) - handle wrap
    mask2 = (h >= lower_deg2) & (h < upper_deg2)

    sat_ok = s >= min_saturation
    val_ok = v >= min_value

    mask = (mask1 | mask2) & sat_ok & val_ok
    return mask

def main():
    # read filename from argv or use default
    infile = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('input.jpg')

    if not infile.exists():
        print(f"[ERROR] Input file '{infile}' not found. Please place your image in the project folder and name it 'input.jpg' or run: python main.py your_image.jpg")
        sys.exit(1)

    img = Image.open(infile).convert('RGB')
    arr = np.array(img)  # shape (H,W,3), uint8

    hsv = rgb_to_hsv_vectorized(arr)

    # Typical thresholds for red — tweak if needed
    # Hue ~0..10 and 350..360, saturation >= 0.35, value >= 0.15
    mask = segment_red_hsv(hsv,
                           lower_deg1=0, upper_deg1=12,
                           lower_deg2=348, upper_deg2=360,
                           min_saturation=0.35, min_value=0.15)

    mask_uint8 = (mask.astype('uint8') * 255)
    mask_img = Image.fromarray(mask_uint8, mode='L')
    mask_img.save('mask.png')
    print("Saved binary mask -> mask.png")

    # create segmented image (show original where mask true, else black)
    segmented_arr = np.zeros_like(arr)
    segmented_arr[mask] = arr[mask]
    segmented_img = Image.fromarray(segmented_arr)
    segmented_img.save('segmented.png')
    print("Saved segmented image -> segmented.png")

    print("Done. If too many or too few pixels are detected for 'red', tweak thresholds in main.py:")
    print(" - change hue ranges (lower_deg1, upper_deg1, lower_deg2, upper_deg2)")
    print(" - change min_saturation and min_value")

if __name__ == "__main__":
    main()
