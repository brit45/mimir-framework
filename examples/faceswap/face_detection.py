"""Détection de visages complets par YuNet (OpenCV Zoo, licence MIT)."""
import json
import math
from pathlib import Path


def detect(cv2, path, index=0, verbose=True):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'image illisible : {path}')
    model = Path(__file__).with_name('models')/'face_detection_yunet_2023mar.onnx'
    if not model.is_file():
        raise ValueError(f'modèle de détection absent : {model}')
    height, width = image.shape[:2]
    scale = min(1., 960/max(height, width))
    small = cv2.resize(image, (round(width*scale), round(height*scale)))
    detector = cv2.FaceDetectorYN.create(str(model), '', (small.shape[1], small.shape[0]), .85, .3, 5000)
    _, rows = detector.detect(small)
    faces = []
    for row in ([] if rows is None else rows):
        x, y, w, h = map(float, row[:4])
        points = row[4:14].reshape(5, 2)
        # Exiger une géométrie faciale complète : deux yeux et deux coins de bouche.
        eyes = sorted(points[:2], key=lambda p: float(p[0]))
        mouth = points[3:5]
        eye_distance = math.dist(eyes[0], eyes[1])
        if w <= 0 or h <= 0 or not .15*w < eye_distance < .85*w:
            continue
        if float(mouth[:, 1].mean())-float(points[:2, 1].mean()) < .15*h:
            continue
        if not all(x-.1*w <= px <= x+1.1*w and y-.1*h <= py <= y+1.1*h for px, py in points):
            continue
        x0, y0 = max(0, math.floor(x/scale)), max(0, math.floor(y/scale))
        x1, y1 = min(width, math.ceil((x+w)/scale)), min(height, math.ceil((y+h)/scale))
        if x1-x0 < 2 or y1-y0 < 2:
            continue
        if not all(x0 <= px/scale < x1 and y0 <= py/scale < y1 for px, py in points):
            continue
        faces.append(dict(box=[x0, y0, x1-x0, y1-y0],
                          landmarks=(points/scale).tolist(), confidence=float(row[14])))
    faces.sort(key=lambda face: (-face['box'][2]*face['box'][3], face['box'][0], face['box'][1]))
    if not faces:
        raise ValueError(f'aucun visage complet détecté (deux yeux et bouche requis) : {path}')
    if index < 0 or index >= len(faces):
        raise ValueError(f'indice {index} invalide : {len(faces)} visage(s) dans {path}')
    selected = faces[index]
    if verbose:
        print(json.dumps(dict(image=str(path), faces=len(faces), selected=index,
                              detector='yunet', **selected)), flush=True)
    return image, ','.join(map(str, selected['box']))
