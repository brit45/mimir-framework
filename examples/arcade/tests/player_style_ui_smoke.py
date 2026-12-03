#!/usr/bin/env python3
"""Observe a human move, personalized response, persisted weights and opt-in resume."""
from x11_helpers import *
try:
    with tempfile.TemporaryDirectory(prefix="mimir-human-style-") as directory:
        profile=Path(directory)/"player"
        screenshot=ROOT/"examples/arcade/artifacts/preview-player-style.png"
        def human_move(window):
            key(window,0x20)
            click(window,133,471);click(window,83,421)  # b4-a5, genuine human input
            time.sleep(.7);key(window,0x20)
        base=["--game","draughts","--manual","--player-profile",str(profile)]
        first=launch_board_window([*base,"--frames","150","--screenshot",str(screenshot)],human_move)["board_sessions"][0]
        assert first["style_observations"]==1 and first["style_updates"]>0,first
        assert first["moves"]>=2 and first["human"]
        assert first["anticipated_reply"]!="Pas encore de prédiction" and abs(first["style_adaptation"])>1e-9,first
        assert (profile/"draughts-live/latest.json").is_file()
        resumed=launch_board_window([*base,"--resume-player","--frames","45"],lambda window:None)["board_sessions"][0]
        assert resumed["checkpoint_loaded"] and resumed["style_observations"]==1
        assert resumed["current_fingerprint"]==first["current_fingerprint"]
        fresh=launch_board_window([*base,"--frames","45"],lambda window:None)["board_sessions"][0]
        assert not fresh["checkpoint_loaded"] and fresh["updates"]==0 and fresh["style_observations"]==0
        reset=launch_board_window([*base,"--resume-player","--frames","60"],lambda window:key(window,ord('n')))["board_sessions"][0]
        assert reset["updates"]==0 and reset["style_observations"]==0
        reset_loaded=launch_board_window([*base,"--resume-player","--frames","45"],lambda window:None)["board_sessions"][0]
        assert reset_loaded["checkpoint_loaded"] and reset_loaded["updates"]==0 and reset_loaded["style_observations"]==0
        assert screenshot.is_file()
    print("PLAYER_STYLE_UI_OK human_click_only actual_personalized_reply autosave opt_in_resume fresh_default N_reset temporary_profile")
finally:
    lib.XCloseDisplay(display)
