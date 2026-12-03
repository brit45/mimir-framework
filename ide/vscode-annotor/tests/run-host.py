#!/usr/bin/env python3
"""Launch an isolated real VS Code extension host; never touches normal settings."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
code=os.environ.get('VSCODE_BIN','/snap/code/current/usr/share/code/code')
with tempfile.TemporaryDirectory(prefix='annotor-vscode-host-') as tmp:
    temp=Path(tmp);workspace=temp/'workspace';workspace.mkdir()
    for suffix in ('jpg','json'):shutil.copyfile(ROOT/'examples'/f'personnage_exemple.{suffix}',workspace/f'personnage_exemple.{suffix}')
    shutil.copyfile(ROOT/'examples/dataset.index.json',workspace/'dataset.index.json')
    (workspace/'plain.png').write_bytes(bytes.fromhex('89504e470d0a1a0a'))
    (workspace/'package.json').write_text('{"name":"not-an-annotation"}')
    (temp/'profile/User').mkdir(parents=True)
    (temp/'profile/User/settings.json').write_text('{"telemetry.telemetryLevel":"off","update.mode":"none","chat.disableAIFeatures":true,"security.workspace.trust.enabled":false}')
    args=[code,'--no-sandbox','--disable-gpu','--disable-extensions','--skip-welcome','--skip-release-notes','--new-window',
          '--user-data-dir',str(temp/'profile'),'--extensions-dir',str(temp/'extensions'),
          '--extensionDevelopmentPath='+str(HERE),'--extensionTestsPath='+str(HERE/'tests/extension-host.cjs'),str(workspace)]
    env={k:v for k,v in os.environ.items() if not k.startswith('VSCODE_') and k!='ELECTRON_RUN_AS_NODE'}
    env['ELECTRON_DISABLE_SECURITY_WARNINGS']='1'
    result=subprocess.run(args,timeout=100,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        print(result.stdout[-7000:]);result.check_returncode()
    for line in result.stdout.splitlines():
        if 'ANNOTOR_VSCODE_HOST_OK' in line:print(line)
    if 'ANNOTOR_VSCODE_HOST_OK' not in result.stdout:raise RuntimeError('Extension host did not finish its tests')
