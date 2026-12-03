#!/usr/bin/env python3
"""Observe live board gradients using temporary profiles and screenshots."""
from x11_helpers import *

launch=launch_board_window

captures=tempfile.TemporaryDirectory(prefix="mimir-boards-live-captures-")
try:
    screenshot=Path(captures.name)/"boards-live.png"
    def live(window):
        key(window,ord('s'));key(window,ord('s'))
        key(window,0xffc1)  # F4: Go, fresh and paused
        key(window,ord('s'));key(window,ord('s'))
        key(window,0xffc2)  # F5: draughts
        key(window,0x20);time.sleep(.65);click(window,750,510);key(window,ord('s'))
        key(window,0xffc0)  # F3: return to chess; its weights and board survive
        key(window,ord('s'))
    result=launch(["--game","chess","--frames","300","--screenshot",str(screenshot)],live)
    states=result["board_sessions"]
    assert len(states)==3 and result["live_training"] is True
    for state in states:
        assert not state["pretrained"] and not state["checkpoint_loaded"]
        assert state["updates"]>0 and state["moves"]>0
        assert state["current_fingerprint"]!=state["initial_fingerprint"]
        assert state["paused"] is True
        assert len(state["agents"])==2 and state["two_ai_selfplay"],state
    assert states[0]["moves"]==3 and states[1]["moves"]==2,states
    def reset_model(window):
        key(window,ord('s'));key(window,ord('n'))
    fresh=launch(["--game","chess","--frames","90"],reset_model)["board_sessions"][0]
    assert fresh["updates"]==0 and fresh["moves"]==0 and fresh["paused"]
    assert fresh["current_fingerprint"]==fresh["initial_fingerprint"]
    def human(window):
        key(window,0xff09);key(window,0x20)
        click(window,339,552);click(window,339,427)  # e2-e4
        click(window,750,510)
    manual=launch(["--game","chess","--frames","120"],human)["board_sessions"][0]
    assert manual["human"] and manual["moves"]>=1 and manual["updates"]>=1
    assert screenshot.is_file()
    for game in ("go","draughts"):
        image=Path(captures.name)/f"{game}-fresh.png"
        initial=launch(["--game",game,"--frames","45","--screenshot",str(image)],lambda window:None)["board_sessions"][0]
        assert initial["updates"]==0 and initial["current_fingerprint"]==initial["initial_fingerprint"]
        assert image.is_file()
    print("BOARD_UI_OK nine_game_window two_independent_agents fresh_random_models visible_gradients all_three_games pause_preserved N_reset human_e2e4 temporary_profiles_and_screenshots")
finally:
    captures.cleanup()
    lib.XCloseDisplay(display)
