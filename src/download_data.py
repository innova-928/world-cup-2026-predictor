"""Download public data at immutable Git commit revisions, with SHA256 manifests."""
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
LOCK = ROOT / 'data' / 'sources.lock.json'
REPOS = ['martj42/international_results', 'openfootball/worldcup.json']


def get_bytes(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'world-cup-2026-course-project'})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        revisions = json.loads(LOCK.read_text(encoding='utf-8'))
    else:
        revisions = {}
        for repo in REPOS:
            revisions[repo] = json.loads(get_bytes(f'https://api.github.com/repos/{repo}/commits?per_page=1'))[0]['sha']
        LOCK.write_text(json.dumps(revisions, indent=2) + '\n', encoding='utf-8')
    files = [(REPOS[0], 'results.csv', 'results.csv')]
    files += [(REPOS[1], f'{year}/worldcup.json', f'worldcup_{year}.json') for year in range(1986, 2027, 4)]
    files += [(REPOS[0], 'LICENSE', 'international_results_LICENSE'),
              (REPOS[1], 'LICENSE.md', 'worldcup_LICENSE.md')]
    manifest = []
    for repo, source_path, name in files:
        url = f'https://raw.githubusercontent.com/{repo}/{revisions[repo]}/{source_path}'
        payload = get_bytes(url)
        (RAW / name).write_bytes(payload)
        manifest.append({'file': name, 'url': url, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)})
        print(f'Downloaded {name}: {len(payload):,} bytes', flush=True)
    (ROOT / 'data' / 'download_manifest.json').write_text(json.dumps({
        'downloaded_at_utc': datetime.now(timezone.utc).isoformat(), 'files': manifest
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
