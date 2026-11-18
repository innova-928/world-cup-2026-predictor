"""Restore missing raw files from the preserved, checksum-pinned manifest."""
import hashlib
import json
import urllib.request

from .data import ROOT, verify_sources


def main():
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'data/download_manifest.json').read_text(encoding='utf-8'))
    for record in manifest['files']:
        path = raw / record['file']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']:
            continue
        with urllib.request.urlopen(record['url'], timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != record['sha256']:
            raise ValueError(f"Downloaded bytes do not match manifest: {record['file']}")
        path.write_bytes(content)
        print('Restored', path.name)
    print(f'Verified {len(verify_sources())} source files.')


if __name__ == '__main__':
    main()
