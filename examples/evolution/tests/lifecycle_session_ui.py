#!/usr/bin/env python3
"""Check retained parents, actual child selection and the exported live session."""
from x11_helpers import *
import json
import tempfile

def title(window):
    value=C.c_char_p()
    if not lib.XFetchName(display,window,C.byref(value)) or not value:return ''
    result=value.value.decode(errors='replace');lib.XFree(value);return result

def expect(window,process,text):
    deadline=time.monotonic()+5
    while process.poll() is None and time.monotonic()<deadline:
        if text in title(window):return
        time.sleep(.05)
    raise RuntimeError('Expected title '+text+'; got '+title(window))

try:
    with tempfile.TemporaryDirectory(prefix='mimir-life-session-') as output:
        with open('/tmp/mimir-life-session-ui.log','w') as log:
            process=subprocess.Popen([str(binary),'--file','examples/evolution/sequences/chat.fasta','--genetic-config','examples/evolution/genetics/reproductive_ovarian.json','--mate','examples/evolution/sequences/chat.fasta','--mate-config','examples/evolution/genetics/reproductive_testicular.json','--warmup','300','--panel','molecules','--reasoner-out',output,'--frames','540','--screenshot','/tmp/mimir-life-session-ui.png'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+40;window=None
                while time.monotonic()<deadline and process.poll() is None:
                    window=find(root_window,process.pid)
                    if window:break
                    time.sleep(.05)
                if not window:raise RuntimeError('Session window missing')
                time.sleep(.3)
                click(window,1070,695);click(window,1070,695)
                expect(window,process,'Zygote diploide')
                click(window,455,235)
                click(window,1070,695);expect(window,process,'Sujet 1')
                click(window,1070,695);expect(window,process,'Sujet 3')
                resetting='--reset' in sys.argv
                if resetting:
                    click(window,80,150)
                    expect(window,process,'51 bases')
                if process.wait(timeout=45):raise RuntimeError('Session failed')
                session=json.loads((Path(output)/'subjects.json').read_text())
                subjects={s['id']:s for s in session['subjects']}
                if resetting:
                    assert set(subjects)=={1,2},subjects.keys()
                    assert not session['offspring']
                    assert not subjects[1]['life_course']['fertilized']
                    assert subjects[1]['time']<30
                    print('LIFECYCLE_RESET_UI_OK new experiment clears retained subjects and old ancestry')
                else:
                    assert set(subjects)=={1,2,3},subjects.keys()
                    assert subjects[1]['time']>300 and subjects[2]['time']>300
                    assert subjects[3]['time']>0 and subjects[3]['life_course']['fertilized']
                    assert session['offspring'][0]['parent_subject']==1
                    assert session['offspring'][0]['offspring_subject']==3
                    print('LIFECYCLE_SESSION_UI_OK parents remain alive; separate child and parent selection; exported ancestry')
            finally:
                if process.poll() is None:process.terminate();process.wait(timeout=5)
finally:
    lib.XCloseDisplay(display)
