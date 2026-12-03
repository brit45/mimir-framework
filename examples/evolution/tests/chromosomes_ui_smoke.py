#!/usr/bin/env python3
"""Chromosome import and fertilization through the actual GUI, own windows only."""
from x11_helpers import *


def title(window):
    value = C.c_char_p()
    if not lib.XFetchName(display, window, C.byref(value)) or not value:
        return ''
    result = value.value.decode(errors='replace')
    lib.XFree(value)
    return result


def expect_title(window, process, fragment):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and process.poll() is None:
        if fragment in title(window):
            return
        time.sleep(.05)
    raise RuntimeError('Missing GUI state in title: ' + fragment + ' / ' + title(window))


def exercise(name, arguments, action):
    screenshot = Path('/tmp/mimir-' + name + '.png')
    with open('/tmp/mimir-' + name + '.log', 'w') as log:
        process = subprocess.Popen([str(binary), *arguments, '--frames', '420', '--screenshot', str(screenshot)], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            window = None
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline and process.poll() is None:
                window = find(root_window, process.pid)
                if window:
                    break
                time.sleep(.05)
            if not window:
                raise RuntimeError('GUI did not open: ' + name)
            time.sleep(.3)
            action(window, process)
            result = process.wait(timeout=40)
            if result or not screenshot.is_file():
                raise RuntimeError('GUI failed: ' + name)
            print(name.upper() + '_OK', screenshot)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


chromosome_file = Path('/tmp/chr-ui.json')
chromosome_file.write_text((root / 'examples/evolution/genetics/chromosomes_demo.json').read_text())


def import_chromosomes(window, process):
    click(window, 620, 235)
    type_text(window, str(chromosome_file))
    key(window, 'Return')
    click(window, 80, 150)
    expect_title(window, process, '2n=4')
    key(window, 'space')


def fertilize(window, process):
    click(window, 1070, 695)
    click(window, 1070, 695)
    expect_title(window, process, 'Zygote diploide')
    key(window, 'space')


try:
    exercise('chromosomes-import-ui', ['--panel', 'chromosomes'], import_chromosomes)
    exercise('fertilization-ui', [
        '--file', 'examples/evolution/sequences/chat.fasta',
        '--genetic-config', 'examples/evolution/genetics/reproductive_ovarian.json',
        '--mate', 'examples/evolution/sequences/chat.fasta',
        '--mate-config', 'examples/evolution/genetics/reproductive_testicular.json',
        '--warmup', '300', '--panel', 'molecules'], fertilize)
finally:
    lib.XCloseDisplay(display)
