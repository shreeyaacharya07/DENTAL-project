import cv2
import pandas as pd
import numpy as np
import os

def extract_mandible_angle(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)
    if lines is None:
        return None

    angles = []
    for line in lines[:20]:
        rho, theta = line[0]
        angles.append(theta)

    return np.mean(angles) * (180 / np.pi)


def detect_third_molar(angle):
    # Simple rule-based estimation (viva-friendly)
    if angle > 120:
        return "Present"
    elif angle > 100:
        return "Partially Erupted"
    else:
        return "Not Present"


def detect_fillings(image_path):
    img = cv2.imread(image_path, 0)
    if img is None:
        return "Unknown"

    bright_pixels = np.sum(img > 200)
    return "Detected" if bright_pixels > 3000 else "Not Detected"


def identify_victim(test_image):
    df = pd.read_csv("dental_features.csv")

    test_angle = extract_mandible_angle(test_image)
    if test_angle is None:
        return None

    df["difference"] = abs(df["mandible_angle"] - test_angle)
    closest = df.loc[df["difference"].idxmin()]

    score = max(0, 100 - closest["difference"])

    return {
        "image": closest["image"],
        "mandible_angle": round(test_angle, 2),
        "third_molar": detect_third_molar(test_angle),
        "fillings": detect_fillings(test_image),
        "score": round(score, 2),
        "label": closest["label"]
    }
