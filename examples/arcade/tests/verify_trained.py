#!/usr/bin/env python3
"""Check actual learned artifacts and replay held-out games through the native binary."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR", ROOT/"build-evolution"))/"bin/mimir_arcade"
RUN = ROOT/"examples/arcade/artifacts/neon-catch-v2"
ENV = {**os.environ,"OMP_NUM_THREADS":"1","MIMIR_RUNTIME_AUTOTUNE":"0",
    "MIMIR_DISABLE_CUDA":"1","MIMIR_DISABLE_ROCM":"1","MIMIR_DISABLE_OPENCL":"1","MIMIR_DISABLE_VULKAN":"1"}

def run(*arguments,success=True):
    result = subprocess.run([str(BINARY),*arguments],cwd=ROOT,env=ENV,text=True,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    assert (result.returncode==0)==success, result.stdout[-5000:]
    return result.stdout

report = json.loads((RUN/"evaluation.json").read_text())
assert report["framework"]=="Mimir native C++17"
assert report["parameters"]==10051 and report["optimizer_updates"]>0
assert report["selection"]["selection_split"]=="validation"
assert report["selection"]["seed_base"]!=report["test_seed_base"]
assert report["trained"]["episodes"]==report["random"]["episodes"]==200
assert report["trained"]["catch_rate"]>.6
assert report["trained"]["catch_rate"]>report["random"]["catch_rate"]+.35
assert report["trained"]["mean_score"]>report["untrained"]["mean_score"]+100
assert report["trained"]["meteor_hit_rate"]<.15
assert report["planning_horizon"]==3
assert report["raw_dqn"]["mean_score"]>report["random"]["mean_score"]+100
fingerprint = json.loads((RUN/"policy/arcade.json").read_text())["fingerprint"]
assert fingerprint==report["policy_fingerprint"]
output = run("--evaluate","--out",str(RUN))
start = output.index('{\n  "random"')
fresh = json.loads(output[start:])
assert fresh["trained"]==report["trained"], "Native reloaded policy diverged"
assert fresh["raw_dqn"]==report["raw_dqn"], "Raw network reload diverged"
assert fresh["random"]==report["random"], "Baseline game seeds diverged"
assert "ARCADE_TEST_OK" in run("--self-test")
legacy = ROOT/"examples/arcade/artifacts/neon-catch-v1"
if legacy.exists():
    assert "autre jeu" in run("--evaluate","--out",str(legacy),success=False)
run("--resume",success=False)
run("--unknown-option",success=False)
run("--train","--steps","-1",success=False)
run("--train","--out",str(RUN),success=False)  # Never silently overwrite a run.
print("ARCADE_LEARNING_OK held_out_200 random_and_untrained_baselines native_reload raw_dqn_and_planner deterministic_resume legacy_rejected cli_guards")
