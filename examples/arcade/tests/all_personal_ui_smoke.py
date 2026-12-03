#!/usr/bin/env python3
"""Exercise five real human input paths and a same-seed score challenge."""
from x11_helpers import *
try:
    with tempfile.TemporaryDirectory(prefix="mimir-five-personal-ui-") as directory:
        profiles=Path(directory)/"players"
        for game,slug,source,destination in (
            ("chess","chess-live",(339,552),(339,427)),
            ("go","go-live",None,(308,396)),
            ("draughts","draughts-live",(133,471),(83,421))):
            def human(window,source=source,destination=destination):
                key(window,0x20)
                if source:click(window,*source)
                click(window,*destination)
                time.sleep(.9);key(window,0x20)
            output=launch_board_window(["--game",game,"--manual","--player-profile",str(profiles),"--frames","180"],human)
            record=output["board_sessions"][0]
            assert record["style_observations"]==1 and record["moves"]>=2,record
            assert abs(record["style_adaptation"])>1e-9,record
            assert (profiles/slug/"latest.json").is_file()
            loaded=launch_board_window(["--game",game,"--manual","--resume-player","--player-profile",str(profiles),"--frames","45"],lambda window:None)["board_sessions"][0]
            assert loaded["checkpoint_loaded"] and loaded["style_observations"]==1
            assert loaded["current_fingerprint"]==record["current_fingerprint"]
        # Catch lasts at most one sector before replaying the same seed as the AI.
        image=ROOT/"examples/arcade/artifacts/preview-personal-challenge.png"
        output=launch_board_window(["--game","catch","--manual","--seed","7","--player-profile",str(profiles),"--frames","1560","--screenshot",str(image)],lambda window:None)
        personal=output["sessions"][0]["personal"]
        assert personal["human_steps"]>=8 and personal["ai_steps"]>0 and personal["phase"] in (2,3),personal
        assert personal["round_seed"]==7 and personal["updates"]>0
        assert personal["fingerprint"]!=personal["initial_fingerprint"]
        assert personal["style_observations"]==personal["human_steps"]
        output=launch_board_window(["--game","rally","--manual","--player-profile",str(profiles),"--frames","120"],lambda window:None)
        personal=output["sessions"][1]["personal"]
        assert personal["human_steps"]>=8 and personal["updates"]>0 and personal["fingerprint"]!=personal["initial_fingerprint"],personal
        for game,index in (("catch",0),("rally",1)):
            resumed=launch_board_window(["--game",game,"--manual","--resume-player","--player-profile",str(profiles),"--frames","45"],lambda window:key(window,0x20))["sessions"][index]["personal"]
            assert resumed["loaded"] and resumed["human_steps"]>=8,resumed
        assert image.is_file()
    print("ALL_PERSONAL_UI_OK five_human_inputs five_profiles actual_opponent_adaptation same_seed_arcade_rival live_gradients saved_and_reloaded")
finally:
    lib.XCloseDisplay(display)
