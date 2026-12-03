#!/usr/bin/env python3
"""Exercise terminal bottom-row reservation, cleanup and plain redirected output."""
import fcntl
import os
from pathlib import Path
import pty
import struct
import subprocess
import tempfile
import termios
ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='mimir-progress-test-') as directory:
    source=Path(directory)/'progress.cpp'
    binary=Path(directory)/'progress'
    source.write_text('''#include "TokenizerScanProgress.hpp"
#include <thread>
int main(int argc,char** argv) {
    try {
        const std::string mode=argc>1 ? argv[1] : "normal";
        const bool bpe=mode=="bpe";
        TokenizerScanProgress progress(1000,2,bpe?"BPE étude":"tokenizer lecture/ensure",
            bpe?"fusions":"octets",bpe?"threads":"fichiers");
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        progress.update(500,1);
        if(mode=="fail")throw 1;
        progress.finish(mode!="early");
    }catch(int){}
}''')
    subprocess.run(['c++','-std=c++17','-I',str(ROOT/'src'),str(source),'-o',str(binary)],check=True)
    plain=subprocess.run([str(binary)],capture_output=True,check=True).stderr
    assert b'100.0%' in plain and b'1000/1000' in plain and b'\x1b' not in plain
    early=subprocess.run([str(binary),'early'],capture_output=True,check=True).stderr
    assert b'500/1000' in early and b'100.0%' not in early
    for mode in ['normal','fail','early','bpe']:
        master,slave=pty.openpty()
        fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack('HHHH',24,140,0,0))
        process=subprocess.Popen([str(binary),mode],stdout=slave,stderr=slave,
                                 env=dict(os.environ,TERM='xterm'))
        os.close(slave)
        output=b''
        while True:
            try: output+=os.read(master,65536)
            except OSError: break
        os.close(master)
        assert process.wait()==0
        assert b'\x1b[1;23r' in output and b'\x1b[24;1H' in output
        assert b'\x1b[23;1H' in output, 'log cursor must stay above the reserved row'
        assert b'50.0%' in output and b'500/1000' in output
        assert b'\x1b[r' in output, 'scroll region left reserved'
        if mode in ['normal','bpe']: assert b'100.0%' in output
        else: assert b'100.0%' not in output
        if mode=='bpe': assert b'fusions' in output and b'threads' in output and b'octets' not in output
print('TOKENIZER_PROGRESS_OK bottom row, byte progress, normal/error cleanup, redirected output')
