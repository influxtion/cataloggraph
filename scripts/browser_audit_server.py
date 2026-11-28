"""Local-only full-runtime audit. Saves browser outputs, never model inputs."""
import json
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/browser-wasm-v2'
OUT.mkdir(parents=True, exist_ok=True)

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT/'web/dist'), **kwargs)

    def do_GET(self):
        if self.path == '/audit-progress':
            data = {s: json.loads((OUT/f'{s}.json').read_text()) if (OUT/f'{s}.json').exists() else [] for s in ('validation', 'test')}
            body = json.dumps(data).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)
        else:
            super().do_GET()

    def do_POST(self):
        if self.path not in ('/audit-progress/validation', '/audit-progress/test'):
            self.send_error(404); return
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length < 2_000_000:
            self.send_error(400); return
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, list) or any(not isinstance(x, dict) or not 0 <= x.get('probability', -1) <= 1 for x in data):
            self.send_error(400); return
        name = self.path.rsplit('/', 1)[1]
        tmp = OUT/f'{name}.tmp'
        tmp.write_text(json.dumps(data))
        tmp.replace(OUT/f'{name}.json')
        self.send_response(200); self.end_headers(); self.wfile.write(b'OK')

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['v2','v3'],default='v2');parser.add_argument('--port',type=int,default=4176)
    args=parser.parse_args();OUT=ROOT/f'experiments/browser-wasm-{args.variant}';OUT.mkdir(parents=True,exist_ok=True)
    print(f'Audit server: http://127.0.0.1:{args.port}/audit-local.html?model=accurate-{args.variant}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
