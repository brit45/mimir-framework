#!/usr/bin/env python3
"""Exercise only our own window, keeping every Pacman test profile temporary."""
from x11_helpers import *
try:
    with tempfile.TemporaryDirectory(prefix="mimir-pacman-ui-") as directory:
        profiles=Path(directory)/"players"
        base=["--game","pacman","--player-profile",str(profiles)]
        fresh=launch_board_window([*base,"--frames","30"],lambda window:None)["pacman"]
        assert fresh["paused"] and fresh["steps"]==0 and fresh["fingerprint"]==fresh["initial_fingerprint"],fresh
        def learn(window):
            for _ in range(3):key(window,ord('='))
            key(window,0x20);time.sleep(3);key(window,0x20)
        image=Path(os.environ.get("MIMIR_PACMAN_SCREENSHOT",str(Path(directory)/"pacman.png")))
        learned=launch_board_window([*base,"--frames","300","--screenshot",str(image)],learn)["pacman"]
        assert learned["steps"]>=32 and learned["updates"]>0 and learned["paused"],learned
        assert learned["fingerprint"]!=learned["initial_fingerprint"] and image.is_file()
        resumed=launch_board_window([*base,"--resume-player","--frames","30"],lambda window:None)["pacman"]
        assert resumed["loaded"] and resumed["paused"] and resumed["steps"]==learned["steps"],resumed
        assert resumed["fingerprint"]==learned["fingerprint"]
        def manual(window):
            key(window,0xff09);key(window,0xff53);key(window,ord('s'))
        human=launch_board_window([*base,"--frames","90"],manual)["pacman"]
        assert human["human"] and human["steps"]==1,human
        reset=launch_board_window([*base,"--resume-player","--frames","90"],lambda window:key(window,ord('n')))["pacman"]
        assert reset["steps"]==0 and reset["fingerprint"]==reset["initial_fingerprint"],reset
        def switch(window):
            key(window,0xffc4);key(window,ord('s'));key(window,0xffbe);key(window,0xffc4)  # F7, S, F1, F7
        selected=launch_board_window(["--game","catch","--player-profile",str(profiles),"--frames","120"],switch)
        assert selected["game"]=="PACMAN" and selected["pacman"]["steps"]==1,selected
    print("PACMAN_UI_OK F7_menu native_learning manual_keys resume reset switching temporary_profiles")
finally:
    lib.XCloseDisplay(display)
