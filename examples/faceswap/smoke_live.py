#!/usr/bin/env python3
"""Test de la vraie fenêtre Tk et du pipeline natif, sur un affichage disponible."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import cv2
import numpy as np
from live import LiveWindow, compose

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', required=True, type=Path)
parser.add_argument('--target', required=True, type=Path)
parser.add_argument('--with-dataset', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='faceswap-live-test-') as work:
    arguments = SimpleNamespace(source=args.source, target=args.target, output=Path(work)/'result.png',
        source_face=0, target_face=0, epochs=2, image_size=32, threads=2, base_channels=16, latent_channels=32,
        train_dir=Path(work)/'training', checkpoint=None, dataset_root=None, dataset_cropped=False)
    if args.with_dataset:
        arguments.dataset_root = Path(work)/'photos'
        arguments.dataset_root.mkdir()
        assert cv2.imwrite(str(arguments.dataset_root/'photo.png'), cv2.imread(str(args.source)))
    window = LiveWindow(arguments, cv2)
    deadline = time.monotonic()+90
    failures = []
    def verify():
        try:
            if window.face is None:
                assert time.monotonic() < deadline, 'fenêtre sans résultat après 90 secondes'
                window.root.after(200, verify)
                return
            assert window.source_box is not None, 'recadrage source non affiché'
            assert window.source_box[2] > 350 and window.source_box[3] > 450, 'visage source incomplet'
            window.values['opacity'].set(0)
            window.render()
            zero = compose(cv2, window.target, window.face, window.box, opacity=0)
            assert np.array_equal(zero, window.target)
            window.values['opacity'].set(.8)
            window.values['dx'].set(15)
            window.render()
            window.save()
            saved = cv2.imread(str(arguments.output))
            settings = {key: value.get() for key, value in window.values.items()}
            assert abs(settings['opacity']-.8)<1e-5 and abs(settings['dx']-15)<1e-5
            expected = compose(cv2, window.target, window.face, window.box, **settings)
            assert np.array_equal(saved, expected), 'réglages non appliqués à la sauvegarde'
            assert not np.array_equal(saved, window.target)
            assert all(view.image.width()>0 for view in window.views)
            if args.with_dataset:
                files = list(arguments.train_dir.glob('*/model/final/model/training.json'))
                assert len(files)==1
                state = json.loads(files[0].read_text())['loop']
                assert state['global_step']==2, 'dataset non transmis au moteur'
            print('FACESWAP_LIVE_SMOKE_OK', flush=True)
            window.close()
        except Exception as error:
            failures.append(error)
            window.close()
    window.root.after(200, verify)
    window.root.mainloop()
    if failures:
        raise failures[0]
