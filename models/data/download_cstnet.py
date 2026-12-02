import argparse, json, re, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
        self.current = None
        self.name = []
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href', '')
            match = re.match(r'https://drive\.google\.com/(file/d|drive/folders)/([-\w]+)/?', href)
            if match:
                self.current = {'id': match[2], 'folder': match[1] == 'drive/folders'}
                self.name = []
    def handle_data(self, data):
        if self.current is not None:
            self.name.append(data)
    def handle_endtag(self, tag):
        if tag == 'a' and self.current is not None:
            name = ''.join(self.name).strip()
            if not name or name in ('.', '..') or '/' in name or chr(92) in name:
                raise ValueError('Unsafe filename in listing')
            self.current['name'] = name
            self.items.append(self.current)
            self.current = None

def fetch(url):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=45) as response:
                return response.read()
        except (OSError, urllib.error.URLError):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 16))

def embedded(source):
    parser = Links()
    parser.feed(source)
    return parser.items

def index(output):
    root = embedded(Path('/tmp/cstnet-drive-embedded.html').read_text())
    assert root and all(x['folder'] for x in root)
    print(f'Found {len(root)} class folders', flush=True)
    def read_class(entry):
        source = fetch('https://drive.google.com/embeddedfolderview?id=' + entry['id']).decode()
        files = embedded(source)
        if not files or any(x['folder'] or not x['name'].endswith('.pcap') for x in files):
            raise ValueError(f'Unexpected contents in {entry["name"]}')
        return [{'id': f['id'], 'path': entry['name'] + '/' + f['name']} for f in files]
    files = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(read_class, entry): entry['name'] for entry in root}
        for future in as_completed(futures):
            result = future.result()
            files.extend(result)
            print(f'{futures[future]}: {len(result)} captures', flush=True)
    files.sort(key=lambda x: x['path'])
    assert len({x['path'] for x in files}) == len(files)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'source': 'https://drive.google.com/drive/folders/1BUo5TMRuXNvTqNYy0RLeHk4l4Q3BuzSk', 'classes': len(root), 'files': files}
    (output / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Manifest: {len(files)} captures across {len(root)} classes', flush=True)

MAGIC = tuple(bytes.fromhex(x) for x in ('d4c3b2a1','a1b2c3d4','4d3cb2a1','a1b23c4d','0a0d0d0a'))
def download(output, workers, limit):
    manifest = json.loads((output / 'download_manifest.json').read_text())
    files = manifest['files'][:limit] if limit else manifest['files']
    started = time.monotonic()
    failures = []
    count = total_bytes = 0
    def one(entry):
        target = output / 'raw' / entry['path']
        if not target.resolve().is_relative_to((output / 'raw').resolve()):
            raise ValueError('Path outside destination')
        if target.exists():
            data = target.read_bytes()
            if len(data) < 24 or data[:4] not in MAGIC:
                raise ValueError(f'Existing invalid capture: {target}')
            return len(data)
        data = fetch('https://drive.google.com/uc?export=download&id=' + entry['id'])
        if len(data) < 24 or data[:4] not in MAGIC:
            raise ValueError('Drive did not return a PCAP; possibly a quota or confirmation page')
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix('.pcap.part')
        temp.write_bytes(data)
        temp.rename(target)
        return len(data)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, entry): entry for entry in files}
        for future in as_completed(futures):
            entry = futures[future]
            try:
                total_bytes += future.result()
            except Exception as exc:
                failures.append({'path': entry['path'], 'error': str(exc)})
                print(f'ERROR {entry["path"]}: {exc}', flush=True)
            count += 1
            if count % 100 == 0 or count == len(files):
                print(f'{count}/{len(files)} processed, {len(failures)} failed, {total_bytes / 1e6:.1f} MB, {time.monotonic() - started:.0f}s', flush=True)
    (output / 'download_failures.json').write_text(json.dumps(failures, indent=2) + '\n')
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['index', 'download', 'embedded'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'embedded':
        entries = embedded(args.path.read_text())
        print(f'{len(entries)} entries; first 3: {entries[:3]}')
    elif args.action == 'index':
        index(args.path)
    else:
        download(args.path, args.workers, args.limit)
