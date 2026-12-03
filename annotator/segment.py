#!/usr/bin/env python3
import json
import sys

import cv2
import numpy as np


def main():
    if len(sys.argv) != 3:
        raise ValueError("Expected image path and normalized bounding box")
    image = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be decoded")
    height, width = image.shape[:2]
    box = json.loads(sys.argv[2])
    if len(box) != 4 or not all(0 <= value <= 1 for value in box):
        raise ValueError("Invalid bounding box")

    left = max(0, min(width - 1, round(box[0] * width)))
    top = max(0, min(height - 1, round(box[1] * height)))
    right = max(left + 1, min(width, round(box[2] * width)))
    bottom = max(top + 1, min(height, round(box[3] * height)))
    margin = max(4, round(min(right - left, bottom - top) * 0.12))
    crop_left, crop_top = max(0, left - margin), max(0, top - margin)
    crop_right, crop_bottom = min(width, right + margin), min(height, bottom + margin)
    crop = image[crop_top:crop_bottom, crop_left:crop_right]

    mask = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    x1, y1 = left - crop_left, top - crop_top
    x2, y2 = right - crop_left, bottom - crop_top
    mask[y1:y2, x1:x2] = cv2.GC_PR_FGD
    seed_left = x1 + max(0, (x2 - x1) // 4)
    seed_top = y1 + max(0, (y2 - y1) // 4)
    seed_right = max(seed_left + 1, x2 - (x2 - x1) // 4)
    seed_bottom = max(seed_top + 1, y2 - (y2 - y1) // 4)
    mask[seed_top:seed_bottom, seed_left:seed_right] = cv2.GC_FGD

    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(crop, mask, (x1, y1, x2 - x1, y2 - y1), background_model, foreground_model, 5, cv2.GC_INIT_WITH_MASK)
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        raise ValueError("No foreground contour")
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(0.5, perimeter * 0.001)
    polygon = cv2.approxPolyDP(contour, epsilon, True)
    while len(polygon) > 256:
        epsilon *= 1.5
        polygon = cv2.approxPolyDP(contour, epsilon, True)
    if len(polygon) < 3 or cv2.contourArea(polygon) < 4:
        raise ValueError("Foreground contour is too small")
    points = [
        [
            round((int(point[0][0]) + crop_left) / width, 6),
            round((int(point[0][1]) + crop_top) / height, 6),
        ]
        for point in polygon
    ]
    print(json.dumps({"points": points}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
