#!/usr/bin/env python3
"""Régression sur les deux photos de l'exemple : visage entier, pas un œil."""
from pathlib import Path
import tempfile
import cv2
import numpy as np
from face_detection import detect

root = Path(__file__).resolve().parents[2]
source, raw = detect(cv2, root/'examples/IMG_20250111_213002_560.jpg')
x, y, w, h = map(int, raw.split(','))
# Positions de contrôle relevées sur la photo, indépendantes de la sortie du détecteur.
for px, py in [(270, 661), (428, 624), (345, 748), (329, 835), (465, 804)]:
    assert x <= px < x+w and y <= py < y+h, 'un élément du visage source est hors recadrage'
assert w > 350 and h > 450, 'régression : recadrage réduit à un œil'
target, raw = detect(cv2, root/'examples/IMG-20250201-WA0013.jpeg')
x, y, w, h = map(int, raw.split(','))
for px, py in [(649,1552), (924,1528), (784,1727), (695,1859), (942,1838)]:
    assert x <= px < x+w and y <= py < y+h
with tempfile.TemporaryDirectory() as temporary:
    rejected = [('blank.png', np.zeros((320,320,3),dtype=np.uint8)),
                ('old-eye.png', source[550:724,169:343])]
    for name, pixels in rejected:
        path = Path(temporary)/name
        cv2.imwrite(str(path), pixels)
        try:
            detect(cv2, path)
        except ValueError as error:
            assert 'aucun visage complet' in str(error)
        else:
            raise AssertionError(f'{name} est accepté comme visage complet')
print('FACESWAP_FULL_FACE_DETECTION_OK')
