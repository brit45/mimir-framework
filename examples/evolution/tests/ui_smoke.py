#!/usr/bin/env python3
"""Bounded editor integration test; events target only the spawned PID-owned window."""
from x11_helpers import *

screenshot = Path('/tmp/mimir-editor-ui.png')
sequence_file = Path('/tmp/mimir-editor-import.fasta')
sequence_file.write_text((root / 'examples/evolution/sequences/chat.fasta').read_text())
try:
    with open('/tmp/mimir-editor-ui.log', 'w') as log:
        process = subprocess.Popen([str(binary), '--frames', '600', '--screenshot', str(screenshot)], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            window = None
            while time.monotonic() < deadline and process.poll() is None:
                window = find(root_window, process.pid)
                if window:
                    break
                time.sleep(.05)
            if not window:
                raise RuntimeError('Game window not found')
            time.sleep(.2)
            click(window, 120, 78)
            key(window, 'a', control=True)
            type_text(window, 'ATGAAAGCTTAA')
            key(window, 'Home', control=True)
            for _ in range(5):
                key(window, 'Right')
            key(window, 'Delete')
            type_text(window, 'C')
            key(window, 'z', control=True)
            key(window, 'y', control=True)
            click(window, 80, 150)
            assert_applied(window, process, 'Chat', 12)
            click(window, 980, 111)
            type_text(window, str(sequence_file))
            key(window, 'Return')
            time.sleep(.15)
            click(window, 80, 150)
            expected_length = sum(len(line.strip()) for line in sequence_file.read_text().splitlines() if not line.startswith('>'))
            assert_applied(window, process, 'Chat', expected_length)
            click(window, 630, 150)
            deadline = time.monotonic() + 2
            stopped = False
            while time.monotonic() < deadline and process.poll() is None:
                name = C.c_char_p()
                if lib.XFetchName(display, window, C.byref(name)) and name:
                    title = name.value.decode(errors='replace')
                    lib.XFree(name)
                    if 'arrete' in title:
                        stopped = True
                        break
                time.sleep(.05)
            if not stopped:
                raise RuntimeError('Explicit generation stop did not reach the GUI')
            result = process.wait(timeout=20)
            if result or not screenshot.is_file():
                raise RuntimeError('GUI test did not complete: ' + str(result))
            print('EDITOR_UI_OK targeted input, select-all, insert/delete, undo/redo, FASTA import, generate, explicit stop with rendering retained; inspect', screenshot)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
finally:
    lib.XCloseDisplay(display)
