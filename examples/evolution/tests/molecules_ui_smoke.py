#!/usr/bin/env python3
"""Show physiological assemblies and a vascular lesion in the spawned own window."""
from x11_helpers import *

screenshot = Path('/tmp/mimir-molecular-assemblies-ui.png')
try:
    with open('/tmp/mimir-molecular-assemblies-ui.log', 'w') as log:
        process = subprocess.Popen([str(binary), '--file', 'examples/evolution/sequences/chat.fasta',
                                    '--genetic-config', 'examples/evolution/genetics/reproductive_ovarian.json',
                                    '--warmup', '300', '--view', 'fluids', '--panel', 'molecules',
                                    '--frames', '420', '--screenshot', str(screenshot)], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            window = None
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and process.poll() is None:
                window = find(root_window, process.pid)
                if window:
                    break
                time.sleep(.05)
            if not window:
                raise RuntimeError('Physiology window did not open')
            time.sleep(.3)
            click(window, 850, 695)
            click(window, 350, 150)
            click(window, 350, 150)
            time.sleep(2)
            key(window, 'space')
            result = process.wait(timeout=30)
            if result or not screenshot.is_file():
                raise RuntimeError('Physiology GUI failed')
            print('MOLECULAR_ASSEMBLIES_UI_OK vascular injury, accelerated reaction and paused rendering;', screenshot)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
finally:
    lib.XCloseDisplay(display)
