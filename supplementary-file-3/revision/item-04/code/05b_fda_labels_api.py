"""Item #4, step 5b: FDA labels for applications that 05a_fda_labels.py has not extracted yet (free, public).

05a streams openFDA's bulk label export, which is the efficient route for thousands of applications. When the layer
grows by a few targets (the post-cutoff pairs added 53 applications), this fetches only the missing applications
from the openFDA label API (no key needed under 1,000 calls a day) and adds them to cache/fda/labels_subset.json with
the same fields. Applications already checked (found or not) are recorded in the file and never fetched again.

Run: revision/item-03/.venv/bin/python revision/item-04/code/05b_fda_labels_api.py
"""
import json
import time
from pathlib import Path

import requests

FDA_DIR = Path(__file__).resolve().parents[1] / 'cache' / 'fda'
API = 'https://api.fda.gov/drug/label.json'


def main():
    apps = json.loads((FDA_DIR / 'needed_apps.json').read_text())
    path = FDA_DIR / 'labels_subset.json'
    d = json.loads(path.read_text())
    labels = d['labels']
    checked = set(d.get('api_checked', []))
    # needed_apps.bulk.json: the applications 05a looked for in the bulk export (a copy of needed_apps.json then)
    bulk = set(json.loads((FDA_DIR / 'needed_apps.bulk.json').read_text()))
    todo = [a for a in apps if a not in labels and a not in checked and a not in bulk]
    s = requests.Session()
    found = 0
    for a in todo:
        r = s.get(API, params={'search': f'openfda.application_number:"{a}"', 'limit': 100}, timeout=60)
        if r.status_code == 200:
            for lab in r.json().get('results', []):
                of = lab.get('openfda') or {}
                if a not in (of.get('application_number') or []):
                    continue
                labels.setdefault(a, []).append({
                    'effective_time': lab.get('effective_time', ''), 'set_id': lab.get('set_id', ''),
                    'generic_name': of.get('generic_name') or [],
                    'indications': ' '.join(lab.get('indications_and_usage') or [])})
            found += a in labels
        elif r.status_code != 404:
            raise SystemExit(f'openFDA {r.status_code} for {a}: {r.text[:200]}')
        checked.add(a)
        time.sleep(0.3)
    d['api_checked'] = sorted(checked)
    d['api_date'] = time.strftime('%Y-%m-%d')
    path.write_text(json.dumps(d))
    print(f'{len(todo)} applications fetched from the openFDA label API, {found} with a label')


if __name__ == '__main__':
    main()
