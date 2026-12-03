#!/usr/bin/env python3
"""Test réel : recadrages de dataset, cache, liens, entraînement natif et réutilisation."""
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import cv2
import numpy as np
from dataset_training import prepare

root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='faceswap-dataset-test-') as temporary:
    work = Path(temporary)
    data = work/'photos'
    data.mkdir()
    original = cv2.imread(str(root/'examples/IMG_20250111_213002_560.jpg'))
    assert original is not None
    assert cv2.imwrite(str(data/'photo1.png'), original)
    assert cv2.imwrite(str(data/'photo2.png'), cv2.convertScaleAbs(original,alpha=.96))
    assert cv2.imwrite(str(data/'blank.png'), np.zeros((320,320,3),dtype=np.uint8))
    (data/'alias.png').symlink_to(data/'photo1.png')
    (data/'loop').symlink_to(data, target_is_directory=True)
    directory = work/'training'
    first = prepare(cv2, data, directory, 32)
    assert first['count'] == 2
    manifest = Path(first['directory']).parent/'manifest.json'
    report = json.loads(manifest.read_text())
    assert report['skipped'] == 1
    for entry in report['entries']:
        if entry['status'] == 'ready':
            assert entry['box'][2]>350 and entry['box'][3]>450, 'visage incomplet'
            assert cv2.imread(entry['output']).shape == (32,32,3)
    times = {path:path.stat().st_mtime_ns for path in (directory/'prepared/items').glob('*.png')}
    with patch('dataset_training.detect', side_effect=AssertionError('détection recalculée')):
        assert prepare(cv2, data, directory, 32) == first
    assert all(path.stat().st_mtime_ns==stamp for path,stamp in times.items())
    command = [str(root/'examples/faceswap/run.sh'), '--train-only', '--dataset-root', str(data),
               '--train-dir', str(directory), '--epochs', '2', '--image-size', '32',
               '--base-channels', '1', '--latent-channels', '2', '--threads', '1']
    def run():
        result = subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
        assert result.returncode==0,result.stdout
        return result.stdout
    log = run()
    checkpoint = Path(log.split('FACESWAP_TRAIN_OK checkpoint=')[1].splitlines()[0])
    state = json.loads((checkpoint/'model/training.json').read_text())['loop']
    assert state['completed_epochs']==2 and state['global_step']==4
    recipe = json.loads((checkpoint.parent.parent/'recipe.json').read_text())
    assert recipe['images']==2 and recipe['objective']=='person_face_dataset_reconstruction'
    assert 'AUTO_TRAIN_REUSE' in run()
    (data/'photo2.png').unlink()
    smaller = prepare(cv2, data, directory,32)
    assert smaller['count']==1 and smaller['identity']!=first['identity']
    assert len(list(Path(smaller['directory']).glob('*.png')))==1, 'ancienne image conservée dans le dataset actif'
    print('FACESWAP_DATASET_SMOKE_OK')
