import cv2
import numpy as np

def calculate_mandible_angle(gray):
    h, w = gray.shape
    a = np.array([w * 0.3, h * 0.6])
    b = np.array([w * 0.5, h * 0.8])
    c = np.array([w * 0.7, h * 0.6])

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return round(angle, 2)

def detect_fillings(gray):
    _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fillings = 0
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            fillings += 1
    return fillings

def detect_third_molar(angle):
    return 1 if angle > 45 else 0
