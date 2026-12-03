#!/usr/bin/env python3
"""Check native two-agent board learning without retaining trained models."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR", ROOT / "build-evolution")) / "bin/mimir_arcade"
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MIMIR_RUNTIME_AUTOTUNE": "0",
       "MIMIR_DISABLE_CUDA": "1", "MIMIR_DISABLE_ROCM": "1",
       "MIMIR_DISABLE_OPENCL": "1", "MIMIR_DISABLE_VULKAN": "1"}

result = subprocess.run([str(BINARY), "--self-test"], cwd=ROOT, env=ENV,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, timeout=120)
assert result.returncode == 0, result.stdout[-12000:]
assert "BOARD_SELFPLAY_TEST_OK" in result.stdout, result.stdout[-12000:]
assert "BOARD_TEST_OK" in result.stdout and "ALL_PLAYER_GAMES_OK" in result.stdout

with tempfile.TemporaryDirectory(prefix="mimir-selfplay-no-pretraining-") as directory:
    output = Path(directory) / "not-created"
    for game in ("chess", "go", "draughts"):
        for mode in ("--train", "--evaluate", "--resume"):
            refused = subprocess.run([str(BINARY), "--game", game, mode, "--out", str(output)],
                                     cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, timeout=10)
            assert refused.returncode != 0 and "en live" in refused.stdout, (game, mode, refused.stdout)
            assert not output.exists(), "An offline mode wrote board-agent checkpoints"

print("BOARD_SELFPLAY_NATIVE_OK cloned_initial_weights independent_agents native_gradients "
      "opposing_targets terminal_outcomes exact_pair_resume legacy_profiles offline_training_refused")
