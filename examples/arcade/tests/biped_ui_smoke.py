#!/usr/bin/env python3
"""The biped is an autonomous articulated model, with no player driving mode."""
import os
import runpy
from pathlib import Path
os.environ['MIMIR_LOCOMOTION_ONLY']='biped'
runpy.run_path(str(Path(__file__).with_name('locomotion_ui_smoke.py')),run_name='__main__')
