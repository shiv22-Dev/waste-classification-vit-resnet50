"""Local demo launcher for princek34/waste-classification-VIT.
Place beside README.md. Run: py -3.11 run_waste.py (or python run_waste.py).
Use Ctrl+C to stop. Use only with the trusted project files.
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML, WEB, API = (ROOT / name for name in ('ml-service', 'client', 'server'))
VENV = ML / '.venv-demo'
PY = VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
URL = 'http://127.0.0.1:5000'
MODEL = ML / 'resnet50_best.onnx'
SHA = 'bbc03ce471222bf401d25807853e33747feedd57783aba13e6b427a9ade71d4a'
SOURCE = 'https://github.com/princek34/waste-classification-VIT/releases/download/v1.0/resnet50_best.onnx'

def run(args, cwd):
    print('>', *args, flush=True)
    subprocess.run(args, cwd=cwd, check=True)

def get_model():
    if not MODEL.exists():
        print('Downloading ResNet50 (90 MB) from the project release...', flush=True)
        tmp = MODEL.with_suffix('.onnx.part')
        with urllib.request.urlopen(SOURCE, timeout=120) as src, tmp.open('wb') as out:
            shutil.copyfileobj(src, out)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise RuntimeError('Download checksum mismatch. Please try again.')
        tmp.replace(MODEL)
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise RuntimeError('Unexpected model file. Check resnet50_best.onnx before running.')

def setup():
    if not all(p.is_file() for p in (ML/'main.py', API/'index.js', WEB/'package.json')):
        raise RuntimeError('Move this script beside README.md in the extracted project folder.')
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        raise RuntimeError('Use 64-bit Python 3.11 or 3.12.')
    npm = shutil.which('npm.cmd' if os.name == 'nt' else 'npm')
    node = shutil.which('node')
    if not npm or not node:
        raise RuntimeError('Install Node.js 22.12+ or 24 LTS and reopen the terminal.')
    version = subprocess.check_output([node, '--version'], text=True).strip().lstrip('v')
    if tuple(map(int, version.split('.')[:2])) < (22, 12):
        raise RuntimeError('Use Node.js 22.12+ or 24 LTS.')
    for port in (5000, 8000):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Port {port} is busy. Stop the old demo first.')
    if not PY.exists():
        run([sys.executable, '-m', 'venv', str(VENV)], ML)
    if not (VENV / 'ready').exists():
        run([str(PY), '-m', 'pip', 'install', '-r', 'requirements-api.txt'], ML)
        (VENV/'ready').touch()
    get_model()
    for folder in (WEB, API):
        if not (folder/'node_modules' / '.package-lock.json').exists():
            run([npm, 'ci', '--no-audit', '--no-fund'], folder)
    if not (WEB/'dist'/'index.html').is_file():
        run([npm, 'run', 'build'], WEB)
    return node

def main():
    node = setup()
    env = dict(os.environ, PORT='5000', ML_URL='http://127.0.0.1:8000',
               ALLOWED_ORIGINS=URL, MONGO_URI='')
    procs = []
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        procs.append(subprocess.Popen([str(PY), '-m', 'uvicorn', 'main:app',
            '--host', '127.0.0.1', '--port', '8000'], cwd=ML, env=env))
        # The original Express app listens on all interfaces. Limit this demo to the PC.
        start = """import { Server } from 'node:net';
        const listen = Server.prototype.listen;
        Server.prototype.listen = function(port, host, cb) {
          return listen.call(this, port, '127.0.0.1', cb);
        };
        await import('./index.js');"""
        procs.append(subprocess.Popen([node, '--input-type=module', '-e', start], cwd=API, env=env))
        for _ in range(90):
            if any(proc.poll() is not None for proc in procs):
                raise RuntimeError('One service stopped. Check the log above.')
            try:
                with local.open(URL + '/api/wake', timeout=3) as res:
                    ml = json.load(res).get('ml') or {}
                if ml.get('models'):
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('No model loaded. Check the ML logs above.')
        with local.open(URL + '/api/health', timeout=3) as res:
            if not json.load(res)['frontendServed']:
                raise RuntimeError('Frontend missing. Run npm run build in client.')
        print('Models:', ', '.join(ml['models']), '| Ensemble:', ml['ensemble_active'], flush=True)
        print('Local demo (history disabled):', URL, '| Ctrl+C to stop.', flush=True)
        if '--check' in sys.argv:
            return
        webbrowser.open(URL)
        while all(proc.poll() is None for proc in procs):
            time.sleep(1)
        raise RuntimeError('A service stopped. Check the console output.')
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.')
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print('Setup error:', exc, file=sys.stderr)
        sys.exit(1)
