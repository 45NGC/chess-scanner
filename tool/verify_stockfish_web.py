"""Verify vendored Stockfish web assets, optionally restoring exact pinned files."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Restore files from pinned URLs before verification.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'web' / 'stockfish'
    manifest = json.loads((root / 'manifest.json').read_text())
    for entry in manifest['files']:
        target = root / entry['file']
        data = urlopen(entry['url'], timeout=60).read() if args.download else target.read_bytes()
        if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise SystemExit(f'Checksum mismatch: {entry["file"]}')
        if args.download:
            temporary = target.with_suffix(target.suffix + '.tmp')
            temporary.write_bytes(data)
            temporary.replace(target)
        print(f'OK {entry["file"]}')


if __name__ == '__main__':
    main()
