#!/usr/bin/env python3
"""Exercise visible-progress conversion's real PHP API on temporary datasets."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import tempfile
import time
import urllib.error

from smoke import APP, Client, PNG


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jpeg(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['/usr/bin/convert', '-size', '6x4', 'xc:#e83f22', str(path)], check=True)


def main():
    with tempfile.TemporaryDirectory(prefix='annotor-png-progress-') as temporary:
        work = Path(temporary)
        root = work / 'dataset'
        root.mkdir()
        jpeg(root / 'photo.jpg')
        jpeg(root / 'second.jpeg')
        (root / 'already.png').write_bytes(PNG)
        jpeg(root / 'masks' / 'unchanged.jpg')
        (root / 'alias.jpg').symlink_to('already.png')
        originals = {path: digest(path) for path in root.rglob('*') if path.is_file()}
        sessions = work / 'sessions'
        sessions.mkdir()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        command = [os.environ.get('PHP_BIN', 'php'), *shlex.split(os.environ.get('PHP_ARGS', '')),
                   '-d', f'session.save_path={sessions}', '-S', f'127.0.0.1:{port}', '-t', str(APP)]
        with tempfile.TemporaryFile() as server_log:
            server = subprocess.Popen(command, stdout=server_log, stderr=server_log)
            try:
                for _ in range(100):
                    try:
                        client = Client(f'http://127.0.0.1:{port}')
                        break
                    except urllib.error.URLError:
                        if server.poll() is not None:
                            server_log.seek(0)
                            raise RuntimeError(server_log.read().decode())
                        time.sleep(.03)
                else:
                    raise RuntimeError('PHP server unavailable')
                scan = client.post('scan', {'root': str(root)})
                loaded = client.post('load', {'image': 'photo.jpg'})
                annotation = loaded['annotation']
                annotation['captions']['primary'] = 'Annotation originale.'
                annotation['custom_metadata'] = {'preserved': True}
                annotation['entities'] = [{'id': 'person', 'phrase': 'Personnage', 'role': 'primary_subject',
                    'bbox': [.1, .1, .8, .9], 'skeleton': {'name': 'personnalisé', 'points': [
                        {'name': 'main', 'parent': None, 'position': [.4, .5], 'marker': 'hand', 'stance': 'digitigrade',
                         'direction': {'from': [.3, .5], 'to': [.5, .5]}}]}}]
                client.post('save', {'image': 'photo.jpg', 'annotation': annotation, 'revision': loaded['revision']})
                # Preserve a real validation split through each individual step.
                index_path = root / 'dataset.index.json'
                index = json.loads(index_path.read_text())
                train = index['profiles']['annotations']['splits']['train']
                photo = next(entry for entry in train if entry['path'] == 'photo.jpg')
                train.remove(photo)
                index['profiles']['annotations']['splits']['validation'].append(photo)
                index_path.write_text(json.dumps(index))

                plan = client.post('convert', {'action': 'plan'})
                assert plan['total'] == 2 and plan['processed'] == 0 and not plan['done'], plan
                assert plan['files'] == ['photo.jpg', 'second.jpeg']
                assert plan['preserved']['masks'] == 1 and plan['preserved']['symlinks'] == 1
                client.post('convert', {'action': 'step', 'job_id': 'wrong', 'processed': 0}, 409)
                client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 2}, 409)
                client.post('convert', {'action': 'status'}, 403, token='wrong')
                step = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 0})
                assert step['processed'] == step['converted'] == 1 and not step['done'], step
                assert 'files' not in step and 'renamed' not in step and 'errors' not in step
                assert step['result'] == {'source': 'photo.jpg', 'destination': 'photo.png', 'status': 'converted'}
                assert not (root / 'photo.jpg').exists()
                assert (root / 'photo.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
                assert digest(next(root.glob('photo.jpg.converted-*.bak'))) == originals[root / 'photo.jpg']
                expected = copy.deepcopy(annotation)
                expected['image'] = 'photo.png'
                assert json.loads((root / 'photo.json').read_text()) == expected
                current = json.loads(index_path.read_text())
                entry = current['profiles']['annotations']['splits']['validation'][0]
                assert entry['path'] == 'photo.png' and entry['bytes'] == (root / 'photo.png').stat().st_size
                assert entry['sha256'] == digest(root / 'photo.png')
                assert entry['annotation']['sha256'] == digest(root / 'photo.json')
                assert entry['annotation']['bytes'] == (root / 'photo.json').stat().st_size
                state = json.loads((root / '.annotation_state.json').read_text())
                assert state['last_image'] == state['last_annotation'] == 'photo.png'
                assert 'photo.png' in state['annotated'] and 'photo.jpg' not in state['annotated']
                # A lost response must never consume the following image.
                repeated = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 0})
                assert repeated == step
                assert (root / 'second.jpeg').exists()
                stopped = client.post('convert', {'action': 'cancel', 'job_id': plan['job_id']})
                assert stopped['cancelled'] and stopped['done'] and stopped['processed'] == 1
                resumed = client.post('convert', {'action': 'plan'})
                assert resumed['job_id'] == plan['job_id'] and resumed['processed'] == 1 and not resumed['cancelled']
                step = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 1})
                assert step['done'] and step['converted'] == step['processed'] == 2
                status = client.post('convert', {'action': 'status'})
                assert status['renamed'] == {'photo.jpg': 'photo.png', 'second.jpeg': 'second.png'}
                assert (root / 'alias.jpg').is_symlink() and (root / 'alias.jpg').exists()
                assert digest(root / 'masks/unchanged.jpg') == originals[root / 'masks/unchanged.jpg']
                assert digest(root / 'already.png') == originals[root / 'already.png']
                assert client.post('convert', {'action': 'plan'})['total'] == 0
                assert client.post('load', {'image': 'photo.png'})['annotation'] == expected

                # Invalid files remain visible candidates and cannot block valid
                # later files, nor may an existing PNG ever be overwritten.
                (root / 'broken.jpg').write_bytes(b'invalid image')
                jpeg(root / 'fresh.jpg')
                plan = client.post('convert', {'action': 'plan'})
                assert plan['files'] == ['broken.jpg', 'fresh.jpg']
                failed = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 0})
                assert failed['failed'] == failed['processed'] == 1 and not failed['done']
                assert (root / 'broken.jpg').read_bytes() == b'invalid image'
                good = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 1})
                assert good['done'] and good['processed'] == 2 and good['failed'] == good['converted'] == 1
                assert (root / 'fresh.png').is_file()
                (root / 'broken.jpg').unlink()
                jpeg(root / 'collision.jpg')
                (root / 'collision.png').write_bytes(PNG)
                conflict_before = digest(root / 'collision.png')
                plan = client.post('convert', {'action': 'plan'})
                assert plan['files'] == ['collision.jpg']
                conflict = client.post('convert', {'action': 'step', 'job_id': plan['job_id'], 'processed': 0})
                assert conflict['failed'] == 1 and conflict['done']
                assert (root / 'collision.jpg').is_file() and digest(root / 'collision.png') == conflict_before
                (root / 'collision.jpg').unlink()
                (root / 'collision.png').unlink()
                # Preserve targets of known image links instead of breaking
                # aliases while retiring their JPEG source.
                jpeg(root / 'linked-source.jpg')
                (root / 'linked-alias.jpg').symlink_to('linked-source.jpg')
                protected = client.post('convert', {'action': 'plan'})
                assert protected['total'] == 0 and protected['preserved']['linked_sources'] == 1
                assert (root / 'linked-alias.jpg').exists() and (root / 'linked-source.jpg').exists()
                # Dataset-root checks protect other tabs from an old job.
                client.root = str(work)
                client.post('convert', {'action': 'status'}, 409)
                client.root = str(root)
                print('PNG_CONVERSION_API_OK actual progress, JPEGs, metadata/SHA/splits/resume, replay, cancel/resume, invalid images, collisions, masks, symlinks and root/CSRF guards')
            finally:
                server.terminate()
                server.wait(timeout=5)


if __name__ == '__main__':
    main()
