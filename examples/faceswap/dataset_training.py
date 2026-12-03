"""Préparation reprenable des visages d'une personne pour le VAEConv natif."""
import hashlib
import json
import os
from pathlib import Path
import shutil

from face_detection import detect

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.ppm', '.webp', '.bmp', '.tif', '.tiff'}


def digest_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, document):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def prepare(cv2, dataset, directory, size, already_cropped=False):
    import fcntl
    dataset = dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise ValueError(f'--dataset-root doit être un dossier : {dataset}')
    storage = directory.expanduser().resolve()/'prepared'
    if storage.is_relative_to(dataset):
        raise ValueError('le dossier d’entraînement doit être en dehors du dataset')
    # os.walk suit les liens de dossiers, tout en évitant cycles et doublons réels.
    seen_directories, seen_files, inventory = set(), set(), []
    for current, dirs, files in os.walk(dataset, followlinks=True):
        folder = Path(current)
        identity = folder.resolve()
        if identity in seen_directories:
            dirs[:] = []
            continue
        seen_directories.add(identity)
        dirs.sort()
        for name in sorted(files):
            path = folder/name
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            real = path.resolve()
            if real in seen_files:
                continue
            seen_files.add(real)
            inventory.append((path, digest_file(path)))
    inventory.sort(key=lambda entry: str(entry[0]))
    if not inventory:
        raise ValueError(f'aucune image dans {dataset}')
    recipe = dict(version=1, size=size, already_cropped=already_cropped,
                  detector=digest_file(Path(__file__).with_name('models')/'face_detection_yunet_2023mar.onnx'),
                  preparation=digest_file(Path(__file__)),
                  detection=digest_file(Path(__file__).with_name('face_detection.py')))
    recipe_bytes = json.dumps(recipe, sort_keys=True).encode()
    identity = hashlib.sha256(recipe_bytes+json.dumps(
        [(str(path.relative_to(dataset)), digest) for path, digest in inventory]).encode()).hexdigest()
    snapshot = storage/'datasets'/identity
    images = snapshot/'images'
    items = storage/'items'
    snapshot.mkdir(parents=True, exist_ok=True)
    items.mkdir(parents=True, exist_ok=True)
    with (storage/'prepare.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        images.mkdir(exist_ok=True)
        report = []
        print(f'DATASET_PREPARE_START images={len(inventory)} cache={snapshot}', flush=True)
        for index, (path, digest) in enumerate(inventory):
            key = hashlib.sha256(recipe_bytes+digest.encode()).hexdigest()
            cached = items/(key+'.png')
            record = items/(key+'.json')
            state = json.loads(record.read_text()) if record.is_file() else None
            if state and state.get('status') == 'ready':
                loaded = cv2.imread(str(cached))
                if loaded is None or loaded.shape != (size, size, 3):
                    state = None
            if state is None:
                try:
                    if already_cropped:
                        image = cv2.imread(str(path))
                        if image is None:
                            raise ValueError('image illisible')
                        box = [0, 0, image.shape[1], image.shape[0]]
                    else:
                        image, rectangle = detect(cv2, path, verbose=False)
                        box = list(map(int, rectangle.split(',')))
                    x, y, w, h = box
                    crop = cv2.resize(image[y:y+h, x:x+w], (size, size), interpolation=cv2.INTER_AREA)
                    temporary = cached.with_suffix('.tmp.png')
                    if not cv2.imwrite(str(temporary), crop):
                        raise OSError(f'écriture impossible : {temporary}')
                    temporary.replace(cached)
                    state = dict(status='ready', box=box)
                except (ValueError, cv2.error) as error:
                    state = dict(status='skipped', reason=str(error))
                atomic_json(record, state)
            entry = dict(source=str(path), sha256=digest, **state)
            if state['status'] == 'ready':
                output = images/f'{index:08d}.png'
                if not output.is_file():
                    try:
                        os.link(cached, output)
                    except OSError:
                        temporary = output.with_suffix('.tmp.png')
                        shutil.copyfile(cached, temporary)
                        temporary.replace(output)
                entry['output'] = str(output)
            report.append(entry)
            if (index+1)%25 == 0 or index+1 == len(inventory):
                print(f'DATASET_PREPARE_PROGRESS {index+1}/{len(inventory)}', flush=True)
        count = sum(entry['status'] == 'ready' for entry in report)
        document = dict(identity=identity, dataset=str(dataset), recipe=recipe, images=count,
                        skipped=len(report)-count, entries=report)
        atomic_json(snapshot/'manifest.json', document)
        if not count:
            raise ValueError(f'aucun visage exploitable ; rapport : {snapshot/"manifest.json"}')
        print(f'DATASET_PREPARE_OK visages={count} ignorées={len(report)-count} rapport={snapshot/"manifest.json"}', flush=True)
        return dict(identity=identity, directory=str(images), count=count)
