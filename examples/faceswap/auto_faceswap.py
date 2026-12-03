#!/usr/bin/env python3
"""Détecte les visages avec OpenCV, puis exécute le VAEConv natif Mímir."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dataset-root', type=Path, help='photos de la même personne, recherche récursive')
    parser.add_argument('--dataset-cropped', action='store_true', help='images déjà recadrées : ne pas redétecter')
    parser.add_argument('--train-only', action='store_true', help='préparer le dataset et entraîner sans image cible')
    parser.add_argument('--live', action='store_true', help='fenêtre avec aperçu et réglages en direct')
    parser.add_argument('--face-output', type=Path, help='export facultatif du visage reconstruit par Mímir')
    parser.add_argument('--output', type=Path, default=Path('examples/faceswap-resultat.png'))
    parser.add_argument('--detect-only', action='store_true', help='afficher les rectangles sans lancer Mímir')
    parser.add_argument('--source-face', type=int, default=0, help='indice du visage, triés par taille décroissante')
    parser.add_argument('--target-face', type=int, default=0)
    parser.add_argument('--train-dir', type=Path, default=Path('checkpoint/faceswap-auto'),
                        help='cache des entraînements automatiques (si --checkpoint absent)')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--image-size', type=int, default=128, choices=(32, 64, 128))
    parser.add_argument('--base-channels', type=int, default=16, help='capacité des convolutions')
    parser.add_argument('--latent-channels', type=int, default=32, help='canaux du latent')
    parser.add_argument('--threads', type=int, default=2, help='threads CPU du run automatique')
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.base_channels, args.latent_channels) < 1:
        parser.error('époques, threads et nombres de canaux doivent être positifs')
    if args.dataset_root and args.checkpoint:
        parser.error('--dataset-root et --checkpoint sont incompatibles')
    if args.dataset_cropped and not args.dataset_root:
        parser.error('--dataset-cropped requiert --dataset-root')
    if args.train_only:
        if not args.dataset_root or args.live or args.detect_only:
            parser.error('--train-only requiert --dataset-root et exclut --live/--detect-only')
    elif args.source is None or args.target is None:
        parser.error('--source et --target requis hors --train-only')
    try:
        import numpy  # Vérifier explicitement la dépendance binaire avant OpenCV.
        import cv2
    except (ImportError, OSError) as error:
        parser.exit(1, f'Dépendance Python indisponible : {error}\n'
                    'Utiliser ./examples/faceswap/run.sh avec les mêmes arguments ; '
                    'ce lanceur installe NumPy et OpenCV dans un environnement dédié.\n')
    if not hasattr(cv2, 'FaceDetectorYN'):
        parser.exit(1, 'OpenCV 4 requis : installer opencv-python-headless<5.\n')
    root = Path(__file__).resolve().parents[2]
    from auto_train import train_source, cpu_environment
    def train(image=None, rectangle=None):
        prepared = None
        if args.dataset_root:
            from dataset_training import prepare
            prepared = prepare(cv2, args.dataset_root, args.train_dir, args.image_size, args.dataset_cropped)
        return train_source(cv2, image, rectangle, root, args.train_dir, args.epochs,
                            args.image_size, args.threads, args.base_channels,
                            args.latent_channels, prepared=prepared)
    if args.train_only:
        try:
            checkpoint = train()
        except (ValueError, RuntimeError) as error:
            parser.exit(1, str(error)+'\n')
        print(f'FACESWAP_TRAIN_OK checkpoint={checkpoint}')
        return
    if args.live:
        if args.detect_only:
            parser.error('--live et --detect-only sont incompatibles')
        from live import show
        show(args, cv2)
        return
    from face_detection import detect
    try:
        source, sb = detect(cv2, args.source, args.source_face)
        target, tb = detect(cv2, args.target, args.target_face)
    except ValueError as error:
        parser.error(str(error))
    if args.detect_only:
        return
    if args.output.resolve() in (args.source.resolve(), args.target.resolve()):
        parser.error('la sortie doit différer des images originales')
    automatic = args.checkpoint is None
    try:
        checkpoint = train(source, sb) if automatic else args.checkpoint.resolve()
    except (ValueError, RuntimeError) as error:
        parser.exit(1, str(error)+'\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='mimir-faceswap-') as temporary:
        work = Path(temporary)
        for name, image in [('source', source), ('target', target)]:
            if not cv2.imwrite(str(work / (name+'.ppm')), image):
                parser.error('échec de conversion PPM')
        extra = []
        if args.face_output:
            args.face_output.parent.mkdir(parents=True, exist_ok=True)
            if args.face_output.resolve() in (args.source.resolve(), args.target.resolve(), args.output.resolve()):
                parser.error('--face-output doit différer des entrées et de la sortie')
            extra = ['--face-output', str(args.face_output.resolve())]
        subprocess.run([str(root/'run_mimir.sh'), '--lua', 'examples/faceswap/faceswap.lua', '--',
                        '--checkpoint', str(checkpoint), '--source', str(work/'source.ppm'),
                        '--target', str(work/'target.ppm'), '--source-box', sb, '--target-box', tb,
                        '--output', str(work/'result.ppm'), *extra], cwd=root, check=True,
                       env=cpu_environment(args.threads) if automatic else None)
        result = cv2.imread(str(work/'result.ppm'))
        if result is None or not cv2.imwrite(str(args.output), result):
            parser.error('échec d’écriture de la sortie')
    print(f'FACESWAP_AUTO_OK {args.output}')


if __name__ == '__main__':
    main()
