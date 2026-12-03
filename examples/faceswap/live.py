"""Interface locale Tk : inférence Mímir en arrière-plan, fusion interactive."""
import base64
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox


def compose(cv2, target, face, box, opacity=1., feather=.2, scale=1., dx=0., dy=0.):
    import numpy as np
    x, y, w, h = box
    width, height = max(2, round(w*scale)), max(2, round(h*scale))
    left, top = round(x+(w-width)/2+dx), round(y+(h-height)/2+dy)
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(target.shape[1], left+width), min(target.shape[0], top+height)
    result = target.copy()
    if x1 <= x0 or y1 <= y0:
        return result
    # Calcul uniquement dans le rectangle visible, même lorsqu'il dépasse l'image.
    xx = 2*(np.arange(x0, x1, dtype=np.float32)-left+.5)/width-1
    yy = 2*(np.arange(y0, y1, dtype=np.float32)-top+.5)/height-1
    alpha = np.clip((1-np.sqrt(yy[:, None]**2+xx[None, :]**2))/max(.01, feather), 0, 1)*opacity
    patch = cv2.resize(face, (width, height), interpolation=cv2.INTER_LINEAR)
    patch = patch[y0-top:y1-top, x0-left:x1-left]
    roi = target[y0:y1, x0:x1]
    result[y0:y1, x0:x1] = np.clip(np.floor(roi*(1-alpha[..., None])+patch*alpha[..., None]+.5), 0, 255).astype(np.uint8)
    return result


class LiveWindow:
    def __init__(self, args, cv2):
        self.args, self.cv2 = args, cv2
        self.root = tk.Tk()
        self.root.title('Mímir · Faceswap live')
        self.root.geometry('1150x850')
        self.root.minsize(850, 650)
        self.process = None
        self.closed = False
        self.face = self.box = None
        self.source_box = None
        self.pending = None
        self.images = []
        self.work = tempfile.TemporaryDirectory(prefix='mimir-faceswap-live-')
        self.directory = Path(self.work.name)
        self.log = None
        self.status = tk.StringVar(value='Préparation de la détection…')
        ttk.Label(self.root, text='Mímir · Faceswap', font=('', 18, 'bold')).pack(pady=(12, 2))
        ttk.Label(self.root, textvariable=self.status, wraplength=1050).pack(pady=6)
        panes = ttk.Frame(self.root)
        panes.pack(fill='both', expand=True, padx=10)
        self.views = []
        for title in ('Visage source détecté', 'Cible et zone détectée', 'Résultat en direct'):
            frame = ttk.LabelFrame(panes, text=title)
            frame.pack(side='left', fill='both', expand=True, padx=4)
            view = ttk.Label(frame, anchor='center')
            view.pack(fill='both', expand=True)
            self.views.append(view)
        self.source = cv2.imread(str(args.source))
        self.target = cv2.imread(str(args.target))
        if self.source is None or self.target is None:
            self.root.destroy()
            self.work.cleanup()
            raise ValueError('image source ou cible illisible')
        controls = ttk.Frame(self.root)
        controls.pack(fill='x', padx=18, pady=8)
        self.values = {}
        for i, (key, title, low, high, default) in enumerate([
            ('opacity', 'Intensité', 0, 1, 1), ('feather', 'Bord progressif', .01, .6, .2),
            ('scale', 'Taille', .5, 1.5, 1), ('dx', 'Position horizontale', -400, 400, 0),
            ('dy', 'Position verticale', -400, 400, 0)]):
            value = tk.DoubleVar(value=default)
            self.values[key] = value
            ttk.Label(controls, text=title, width=22).grid(row=i, column=0, sticky='w')
            ttk.Scale(controls, from_=low, to=high, variable=value,
                      command=lambda _: self.schedule()).grid(row=i, column=1, sticky='ew')
        controls.columnconfigure(1, weight=1)
        buttons = ttk.Frame(self.root)
        buttons.pack(pady=(0, 12))
        self.save_button = ttk.Button(buttons, text='Enregistrer le résultat', command=self.save, state='disabled')
        self.save_button.pack(side='left', padx=6)
        ttk.Button(buttons, text='Réinitialiser', command=self.reset).pack(side='left', padx=6)
        ttk.Button(buttons, text='Fermer', command=self.close).pack(side='left', padx=6)
        self.display(self.views[0], self.source)
        self.display(self.views[1], self.target)
        self.display(self.views[2], self.target)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(100, self.start)

    def display(self, label, pixels):
        h, w = pixels.shape[:2]
        ratio = min(350/w, 470/h, 1)
        preview = self.cv2.resize(pixels, (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=self.cv2.INTER_AREA)
        ok, encoded = self.cv2.imencode('.png', preview)
        if not ok:
            raise ValueError('aperçu PNG impossible')
        photo = tk.PhotoImage(data=base64.b64encode(encoded.tobytes()))
        label.configure(image=photo)
        label.image = photo

    def start(self):
        # Le sous-processus entraîne si nécessaire puis exécute le vrai modèle natif.
        command = [sys.executable, str(Path(__file__).with_name('auto_faceswap.py')),
                   '--source', str(self.args.source.resolve()), '--target', str(self.args.target.resolve()),
                   '--source-face', str(self.args.source_face), '--target-face', str(self.args.target_face),
                   '--epochs', str(self.args.epochs), '--image-size', str(self.args.image_size),
                   '--threads', str(self.args.threads),
                   '--base-channels', str(self.args.base_channels), '--latent-channels', str(self.args.latent_channels), '--train-dir', str(self.args.train_dir.resolve()),
                   '--output', str(self.directory/'result.png'), '--face-output', str(self.directory/'face.ppm')]
        if getattr(self.args, 'dataset_root', None):
            command += ['--dataset-root', str(self.args.dataset_root.resolve())]
            if self.args.dataset_cropped:
                command += ['--dataset-cropped']
        if self.args.checkpoint:
            command += ['--checkpoint', str(self.args.checkpoint.resolve())]
        self.log = (self.directory/'pipeline.log').open('w')
        try:
            self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            self.status.set(f'Impossible de lancer Mímir : {error}')
            self.log.close()
            return
        self.status.set('Détection, entraînement si nécessaire, puis reconstruction Mímir…')
        self.root.after(150, self.poll)

    def poll(self):
        if self.closed:
            return
        text = (self.directory/'pipeline.log').read_text(errors='replace')
        for line in text.splitlines():
            if line.startswith('{'):
                try:
                    detection = json.loads(line)
                    if Path(detection['image']) == self.args.source.resolve() and self.source_box is None:
                        self.source_box = detection['box']
                        x, y, w, h = self.source_box
                        self.display(self.views[0], self.source[y:y+h, x:x+w])
                    if Path(detection['image']) == self.args.target.resolve() and self.box is None:
                        self.box = detection['box']
                        x, y, w, h = self.box
                        marked = self.target.copy()
                        self.cv2.rectangle(marked, (x,y), (x+w,y+h), (60,220,80), max(2, self.target.shape[0]//300))
                        self.display(self.views[1], marked)
                except (ValueError, KeyError):
                    pass
        if 'DATASET_PREPARE_START' in text and 'DATASET_PREPARE_OK' not in text:
            progress = [line for line in text.splitlines() if line.startswith('DATASET_PREPARE_PROGRESS')]
            self.status.set('Recadrage du dataset · '+(progress[-1].split()[-1] if progress else 'en préparation'))
        if 'Journal : ' in text:
            path = Path(text.split('Journal : ', 1)[1].splitlines()[0])
            if path.is_file() and 'AUTO_TRAIN_OK' not in text:
                import re
                epochs = re.findall(r'Epoch (\d+/\d+)', path.read_text(errors='replace'))
                self.status.set('Entraînement Mímir · époque '+(epochs[-1] if epochs else 'en préparation'))
        if self.process.poll() is None:
            if 'AUTO_TRAIN_OK' in text or 'AUTO_TRAIN_REUSE' in text:
                self.status.set('Reconstruction du visage par Mímir…')
            self.root.after(200, self.poll)
            return
        self.log.close()
        if self.process.returncode:
            self.status.set('Échec du traitement. Les réglages restent disponibles après un lancement réussi.')
            messagebox.showerror('Faceswap', '\n'.join(text.splitlines()[-18:]), parent=self.root)
            return
        self.face = self.cv2.imread(str(self.directory/'face.ppm'))
        if self.face is None or self.box is None:
            self.status.set('Visage reconstruit ou rectangle cible absent.')
            return
        self.save_button.configure(state='normal')
        self.status.set('Prêt · ajustez la fusion en direct, puis enregistrez. Reconstruction à partir d’une photo : qualité limitée.')
        self.render()
        print('FACESWAP_LIVE_READY', flush=True)

    def schedule(self):
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(40, self.render)

    def render(self):
        self.pending = None
        if self.face is None:
            return
        # La composition d'aperçu se fait à résolution réduite pour garder les sliders fluides.
        factor = min(1, 750/max(self.target.shape[:2]))
        small = self.cv2.resize(self.target, None, fx=factor, fy=factor, interpolation=self.cv2.INTER_AREA)
        box = [round(v*factor) for v in self.box]
        settings = {key: value.get() for key, value in self.values.items()}
        settings['dx'] *= factor
        settings['dy'] *= factor
        self.display(self.views[2], compose(self.cv2, small, self.face, box, **settings))

    def reset(self):
        for key, value in dict(opacity=1, feather=.2, scale=1, dx=0, dy=0).items():
            self.values[key].set(value)
        self.schedule()

    def save(self):
        if self.face is None:
            return
        output = self.args.output.resolve()
        if output in (self.args.source.resolve(), self.args.target.resolve()):
            messagebox.showerror('Sortie', 'Choisir une sortie distincte des photos originales.', parent=self.root)
            return
        result = compose(self.cv2, self.target, self.face, self.box,
                         **{key: value.get() for key, value in self.values.items()})
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            if not self.cv2.imwrite(str(output), result):
                raise OSError('écriture refusée')
        except (OSError, self.cv2.error) as error:
            messagebox.showerror('Enregistrement', str(error), parent=self.root)
            return
        self.status.set(f'Enregistré : {output}')
        print(f'FACESWAP_LIVE_SAVED {output}', flush=True)

    def close(self):
        self.closed = True
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        if self.log and not self.log.closed:
            self.log.close()
        self.root.destroy()
        self.work.cleanup()


def show(args, cv2):
    try:
        window = LiveWindow(args, cv2)
        window.root.mainloop()
    except tk.TclError as error:
        raise SystemExit(f'Interface graphique indisponible : {error}') from error
