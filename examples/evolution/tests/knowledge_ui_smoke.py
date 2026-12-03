#!/usr/bin/env python3
"""Exercise the documentary browser in a PID-owned X11 window; capture for visual review."""
from x11_helpers import *

# Optional binary override supports an isolated native build during a framework rebuild.
simulation = '--simulation' in sys.argv[1:]
cycle = '--cycle' in sys.argv[1:]
arguments = [arg for arg in sys.argv[1:] if arg not in {'--simulation','--cycle'}]
executable = Path(arguments[0]) if arguments else binary
screenshot = Path('/tmp/mimir-lifecycle-browser.png' if cycle else '/tmp/mimir-biology-browser-simulation.png' if simulation else '/tmp/mimir-biology-browser-search.png')
try:
    with open('/tmp/mimir-biology-browser-search.log','w') as log:
        process = subprocess.Popen([str(executable),*([] if simulation else ['--knowledge']),'--frames','300','--screenshot',str(screenshot)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+30;window=None
            while time.monotonic()<deadline and process.poll() is None:
                window=find(root_window,process.pid)
                if window:break
                time.sleep(.05)
            if not window:raise RuntimeError('Knowledge window did not open')
            time.sleep(.3)
            if simulation:
                click(window,1110,30)
                key(window,'Escape')
                click(window,1110,30)
            if cycle:
                click(window,970,35)
                click(window,180,376)
            else:
                key(window,'a',control=True)
                type_text(window,'actin')
                key(window,'Down');key(window,'Up')
            # Scroll the selected rule to its complete source link, then return to its definition.
            send(window,4,5,x=900,y=530);send(window,5,5,x=900,y=530)
            time.sleep(.2)
            send(window,4,4,x=900,y=530);send(window,5,4,x=900,y=530)
            if process.wait(timeout=20) or not screenshot.is_file():raise RuntimeError('Knowledge browser failed')
            print('KNOWLEDGE_UI_EVENTS_OK search, selection and scrolling; visual review required:',screenshot)
        finally:
            if process.poll() is None:process.terminate();process.wait(timeout=5)
finally:
    lib.XCloseDisplay(display)
