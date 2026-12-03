#!/usr/bin/env python3
"""Replay Rally through native Mimir and reject cross-game checkpoints."""
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
BINARY=Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR",ROOT/"build-evolution"))/"bin/mimir_arcade"
RUN=ROOT/"examples/arcade/artifacts/neon-rally-v1"
ENV={**os.environ,"OMP_NUM_THREADS":"1","MIMIR_RUNTIME_AUTOTUNE":"0",
     "MIMIR_DISABLE_CUDA":"1","MIMIR_DISABLE_ROCM":"1","MIMIR_DISABLE_OPENCL":"1","MIMIR_DISABLE_VULKAN":"1"}

def run(*args,success=True):
    p=subprocess.run([str(BINARY),*args],cwd=ROOT,env=ENV,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    assert (p.returncode==0)==success,p.stdout[-4000:]
    return p.stdout

report=json.loads((RUN/"evaluation.json").read_text())
assert report["game"]=="NEON RALLY" and report["parameters"]==10051
assert report["selection"]["seed_base"]!=report["test_seed_base"]
assert report["trained"]["return_rate"]>.95 and report["trained"]["completion_rate"]>.95
assert report["raw_dqn"]["mean_score"]>report["random"]["mean_score"]+100
output=run("--game","rally","--evaluate")
fresh=json.loads(output[output.index('{\n  "random"'):])
for key in ("trained","raw_dqn","random"):
    assert fresh[key]==report[key],(key,fresh[key],report[key])
assert "autre jeu" in run("--game","rally","--evaluate","--out",
    str(ROOT/"examples/arcade/artifacts/neon-catch-v2"),success=False)
run("--game","invalid",success=False)
print("RALLY_LEARNING_OK native_reload held_out_200 games_isolated trained_and_random_baselines")
