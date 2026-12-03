#!/usr/bin/env python3
"""Exercise two native board agents in their real window, with temporary profiles."""
from x11_helpers import *

GAME_NAMES = {"chess": "ÉCHECS", "go": "GO 9 × 9", "draughts": "DAMES 10 × 10"}
GAME_KEYS = {"chess": 0xffc0, "go": 0xffc1, "draughts": 0xffc2}
os.environ.update(MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1",
                  MIMIR_DISABLE_OPENCL="1", MIMIR_DISABLE_VULKAN="1")


def board_state(result, game):
    return next(state for state in result["board_sessions"] if state["game"] == GAME_NAMES[game])


def agents(state):
    pair = {agent["id"]: agent for agent in state["agents"]}
    assert set(pair) == {"A", "B"}, state
    assert pair["A"]["side"] == -pair["B"]["side"], pair
    assert pair["A"]["parameters"] == pair["B"]["parameters"] > 0, pair
    assert state["updates"] == sum(agent["updates"] for agent in pair.values()), state
    assert state["samples"] == sum(agent["samples"] for agent in pair.values()), state
    return pair


def learning_state(pair):
    # A new round can exchange colours without changing either learned model.
    return {name: {key: value for key, value in agent.items() if key != "side"}
            for name, agent in pair.items()}


def launch(game, profiles, actions, *, resume=False, frames=90):
    arguments = ["--game", game, "--player-profile", str(profiles), "--frames", str(frames)]
    if resume:
        arguments.append("--resume-player")
    return board_state(launch_board_window(arguments, actions), game)


try:
    with tempfile.TemporaryDirectory(prefix="mimir-board-selfplay-ui-") as directory:
        profiles = Path(directory) / "players"
        first_turn, second_turn = {}, {}

        for game in GAME_NAMES:
            fresh = launch(game, profiles, lambda window: None, frames=45)
            pair = agents(fresh)
            assert fresh["paused"] and not fresh["human"] and fresh["two_ai_selfplay"], fresh
            assert not fresh["checkpoint_loaded"] and fresh["moves"] == fresh["updates"] == 0, fresh
            assert pair["A"]["current_fingerprint"] == pair["B"]["current_fingerprint"], pair
            assert all(agent["updates"] == 0 and agent["current_fingerprint"] == agent["initial_fingerprint"]
                       for agent in pair.values()), pair

            one = launch(game, profiles, lambda window: key(window, ord("s")))
            pair = agents(one)
            assert one["paused"] and one["moves"] == 1 and one["style_observations"] == 0, one
            assert pair["A"]["moves"] == 1 and pair["A"]["updates"] > 0, pair
            assert pair["A"]["current_fingerprint"] != pair["A"]["initial_fingerprint"], pair
            assert pair["B"]["moves"] == pair["B"]["updates"] == 0, pair
            assert pair["B"]["current_fingerprint"] == pair["B"]["initial_fingerprint"], pair
            first_turn[game] = one
            assert (profiles / {"chess": "chess-live", "go": "go-live", "draughts": "draughts-live"}[game] / "latest.json").is_file(), \
                "Auto-play learning was not saved without human observations"

            loaded = launch(game, profiles, lambda window: None, resume=True, frames=45)
            assert loaded["checkpoint_loaded"] and loaded["paused"], loaded
            assert loaded["board"] == one["board"] and loaded["agents"] == one["agents"], loaded
            assert loaded["moves"] == one["moves"] and loaded["updates"] == one["updates"], loaded

            two = launch(game, profiles, lambda window: key(window, ord("s")), resume=True)
            pair = agents(two)
            assert two["paused"] and two["moves"] == 2 and two["style_observations"] == 0, two
            assert pair["B"]["moves"] == 1 and pair["B"]["updates"] > 0, pair
            assert pair["B"]["current_fingerprint"] != pair["B"]["initial_fingerprint"], pair
            if not two["board"]["done"]:
                assert pair["A"]["current_fingerprint"] == agents(one)["A"]["current_fingerprint"], \
                    "B's turn modified A outside terminal outcome learning"
            second_turn[game] = two

        def all_games(window):
            key(window, ord("s"))
            key(window, GAME_KEYS["go"])
            key(window, ord("s"))
            key(window, GAME_KEYS["draughts"])
            key(window, ord("s"))
            key(window, GAME_KEYS["chess"])
            key(window, ord("s"))

        switched = launch_board_window(["--game", "chess", "--player-profile", str(profiles),
                                       "--frames", "300"], all_games)
        assert switched["switches"] == 3, switched
        for game in GAME_NAMES:
            state = board_state(switched, game)
            expected = second_turn[game] if game == "chess" else first_turn[game]
            assert state["paused"] and state["board"] == expected["board"], state
            assert state["agents"] == expected["agents"], "Switching games changed their independent agents"

        def continuous(window):
            for index, game in enumerate(GAME_NAMES):
                if index:
                    key(window, GAME_KEYS[game])
                for _ in range(2):
                    key(window, ord("="))
                click(window, 750, 510)
                time.sleep(1.5)
                click(window, 750, 510)

        image = Path(directory) / "selfplay.png"
        live = launch_board_window(["--game", "chess", "--player-profile", str(profiles),
                                   "--frames", "720", "--screenshot", str(image)], continuous)
        for game in GAME_NAMES:
            state = board_state(live, game)
            pair = agents(state)
            assert state["paused"] and state["two_ai_selfplay"] and not state["human"], state
            assert state["moves"] >= 2 and state["style_observations"] == 0, state
            assert all(agent["updates"] > 0 and agent["moves"] > 0 for agent in pair.values()), pair
            assert pair["A"]["current_fingerprint"] != pair["B"]["current_fingerprint"], pair
        assert image.is_file()

        saved = board_state(live, "chess")
        reloaded = launch("chess", profiles, lambda window: None, resume=True, frames=45)
        assert reloaded["board"] == saved["board"] and reloaded["agents"] == saved["agents"], reloaded
        retried = launch("chess", profiles, lambda window: key(window, ord("r")), resume=True)
        assert retried["paused"] and retried["board"]["ply"] == 0, retried
        assert learning_state(agents(retried)) == learning_state(agents(reloaded)), \
            "R discarded one agent's learning or optimizer state"

        def human(window):
            key(window, 0xff09)
            click(window, 750, 510)
            click(window, 339, 552)
            click(window, 339, 427)
            time.sleep(.3)
            click(window, 750, 510)

        human_state = launch("chess", profiles, human, frames=180)
        pair = agents(human_state)
        assert human_state["human"] and not human_state["two_ai_selfplay"] and human_state["style_observations"] == 1, human_state
        assert pair["A"]["updates"] > 0 and pair["B"]["updates"] == 0, pair
        assert pair["B"]["current_fingerprint"] == pair["B"]["initial_fingerprint"], pair

        sentinel = profiles / "unrelated-profile/sentinel.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("keep this profile")
        reset = launch("chess", profiles, lambda window: key(window, ord("n")), resume=True)
        pair = agents(reset)
        assert reset["paused"] and reset["moves"] == reset["updates"] == 0, reset
        assert pair["A"]["current_fingerprint"] == pair["B"]["current_fingerprint"], pair
        assert all(agent["current_fingerprint"] == agent["initial_fingerprint"] for agent in pair.values()), pair
        assert sentinel.read_text() == "keep this profile"

    print("BOARD_SELFPLAY_UI_OK chess_go_draughts identical_start independent_gradients "
          "continuous_two_agent_play isolated_human_style exact_pair_resume R_keep N_reset temporary_profiles")
finally:
    lib.XCloseDisplay(display)
