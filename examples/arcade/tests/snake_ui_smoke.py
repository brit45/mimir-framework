#!/usr/bin/env python3
"""Real Snake trials in the window; all learned test weights stay temporary."""
from x11_helpers import *
try:
    with tempfile.TemporaryDirectory(prefix="mimir-snake-ui-") as directory:
        profiles=Path(directory)/"players"
        base=["--game","snake","--player-profile",str(profiles)]
        fresh=launch_board_window([*base,"--frames","45"],lambda window:None)["snake"]
        assert fresh["steps"]==0 and fresh["updates"]==0 and fresh["paused"]
        assert fresh["fingerprint"]==fresh["initial_fingerprint"]
        def retry(window):
            for _ in range(4):key(window,ord('='))
            key(window,0x20);time.sleep(2.5);key(window,0x20)
        image=ROOT/"examples/arcade/artifacts/preview-snake-trials.png"
        learned=launch_board_window([*base,"--frames","330","--screenshot",str(image)],retry)["snake"]
        assert learned["steps"]>=64 and learned["updates"]>0,learned
        assert learned["completed"]>1 and learned["attempts"]>1 and learned["paused"],learned
        assert learned["fingerprint"]!=learned["initial_fingerprint"] and learned["human_choices"]==0
        resumed=launch_board_window([*base,"--resume-player","--frames","45"],lambda window:None)["snake"]
        assert resumed["loaded"] and resumed["paused"] and resumed["steps"]==learned["steps"]
        assert resumed["fingerprint"]==learned["fingerprint"]
        def human(window):
            key(window,0xff09);key(window,0xff52);key(window,ord('s'))  # Tab, up, one actual human step
        human_state=launch_board_window([*base,"--frames","90"],human)["snake"]
        assert human_state["human"] and human_state["steps"]==1 and human_state["human_choices"]==1
        reset=launch_board_window([*base,"--resume-player","--frames","90"],lambda window:key(window,ord('n')))["snake"]
        assert reset["steps"]==0 and reset["updates"]==0 and reset["fingerprint"]==reset["initial_fingerprint"]
        def switch(window):
            key(window,0xffc3);key(window,ord('s'));key(window,0xffbe);key(window,0xffc3) # F6, S, F1, F6
        selected=launch_board_window(["--game","catch","--player-profile",str(profiles),"--frames","120"],switch)
        assert selected["game"]=="SNAKE" and selected["snake"]["steps"]==1
        assert image.is_file()
    print("SNAKE_UI_OK F6_same_window fresh_model actual_retries live_gradients no_expert opt_in_resume manual_keys reset temporary_checkpoints")
finally:
    lib.XCloseDisplay(display)
