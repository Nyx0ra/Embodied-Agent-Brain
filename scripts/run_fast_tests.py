"""Run the complete offline fast pytest subset without credential or egress access."""
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
KEYS = ('DASHSCOPE_API_KEY', 'OPENAI_API_KEY', 'QWEN_API_KEY')
for name in KEYS:
    os.environ.pop(name, None)
if sys.platform == 'win32':
    import winreg
    _query = winreg.QueryValueEx
    def offline_query(key, name):
        if name in KEYS:
            raise FileNotFoundError('Offline tests: credential lookup disabled')
        return _query(key, name)
    winreg.QueryValueEx = offline_query
_connect = socket.socket.connect
def offline_connect(self, address):
    if isinstance(address, tuple) and address[0] not in ('127.0.0.1', '::1', 'localhost'):
        raise RuntimeError('Offline tests: external connections prohibited')
    return _connect(self, address)
socket.socket.connect = offline_connect

import pytest
raise SystemExit(pytest.main(['-c', str(ROOT/'pytest.ini'), '-q', '--tb=short',
    '-m', 'not api and not gpu and not slow and not integration_live', *sys.argv[1:]]))
