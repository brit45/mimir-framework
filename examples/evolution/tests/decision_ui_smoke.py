#!/usr/bin/env python3
"""Show and verify a frozen native policy reloaded from an actual learned checkpoint."""
from x11_helpers import *
import json
import tempfile

try:
    with tempfile.TemporaryDirectory(prefix='mimir-policy-ui-') as directory:
        directory=Path(directory);source=directory/'trained';output=directory/'observed'
        environment={**os.environ,'OMP_NUM_THREADS':'2'}
        with open('/tmp/mimir-policy-ui-training.log','w') as log:
            subprocess.run([str(binary),'--simulate','120','--life-report',str(directory/'train.json'),'--reasoner-out',str(source)],cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
        before=json.loads((source/'reasoning.json').read_text())
        with open('/tmp/mimir-policy-ui.log','w') as log:
            process=subprocess.Popen([str(binary),'--reasoner-in',str(source),'--decision-mode','frozen','--warmup','120','--panel','decisions','--reasoner-out',str(output),'--frames','60','--screenshot','/tmp/mimir-policy-frozen-ui.png'],cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
            try:
                if process.wait(timeout=60):raise RuntimeError('Frozen policy GUI failed')
                after=json.loads((output/'reasoning.json').read_text())
                assert before['weights_fingerprint']==after['weights_fingerprint']
                assert after['online_updates']==0 and after['reflections']>0
                assert after['loaded_from']==str(source)
                assert not after['learning_enabled'] and after['neural_ranking']
                assert Path('/tmp/mimir-policy-frozen-ui.png').is_file()
                print('DECISION_UI_OK native checkpoint reused; weights frozen; prequential metrics displayed')
            finally:
                if process.poll() is None:process.terminate();process.wait(timeout=5)
finally:
    lib.XCloseDisplay(display)
