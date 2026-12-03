#!/usr/bin/env python3
"""Test natif CPU : apprentissage, réutilisation et reprise sans marqueur final."""
import json
from pathlib import Path
import tempfile
import subprocess
from unittest.mock import patch
import cv2
import numpy as np
from auto_train import train_source

root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='mimir-faceswap-train-test-') as temporary:
    source = np.zeros((32, 32, 3), dtype=np.uint8)
    source[:, :, 0] = np.arange(32, dtype=np.uint8)*7
    source[:, :, 1] = 90
    source[:, :, 2] = 180
    arguments = (cv2, source, '0,0,32,32', root, Path(temporary), 2, 32, 1)
    checkpoint = train_source(*arguments)
    run = checkpoint.parent.parent
    assert (checkpoint/'model'/'architecture.json').is_file()
    assert (run/'completed.json').is_file()
    first_log = (run/'train.log').read_bytes()
    assert b'global_step=6' in first_log, 'les deux époques n’ont pas été exécutées'
    assert train_source(*arguments) == checkpoint
    assert (run/'train.log').read_bytes() == first_log, 'la réutilisation relance l’entraînement'
    (run/'completed.json').unlink()
    assert train_source(*arguments) == checkpoint
    log = (run/'train.log').read_text()
    assert 'Serialization.load(resume)' not in log or 'failed' not in log
    assert json.loads((run/'completed.json').read_text())['checkpoint'] == str(checkpoint)
    assert 'global_step=12' not in log, 'la reprise a répété les époques déjà effectuées'
    # Effectuer réellement une époque sur les deux prévues, puis reprendre.
    partial = (cv2, source, '0,0,32,32', root, Path(temporary)/'partial', 2, 32, 1)
    native_run = subprocess.run
    def one_epoch(command, **kwargs):
        command = list(command)
        command[command.index('--epochs')+1] = '1'
        return native_run(command, **kwargs)
    with patch('auto_train.subprocess.run', side_effect=one_epoch):
        try:
            train_source(*partial)
        except RuntimeError as error:
            assert 'interrompu avant le budget' in str(error)
        else:
            raise AssertionError('run partiel marqué complet')
    resumed = train_source(*partial)
    training = json.loads((resumed/'model'/'training.json').read_text())
    assert training['loop']['completed_epochs'] == 2
    assert training['loop']['global_step'] == 6
    print('FACESWAP_AUTO_TRAIN_SMOKE_OK')
