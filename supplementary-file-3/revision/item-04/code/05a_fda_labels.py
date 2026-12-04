"""Item #4, step 5a: extract the FDA labels the overlay needs from openFDA's bulk label export (free, public).

openFDA's label API allows ~1,000 calls/day without a key, and the overlay needs ~3,400 NDA/BLA labels, so this
streams the bulk export instead: each of the 14 zip parts is downloaded to cache/fda/, parsed as a stream (ijson),
and deleted. Kept per label: application numbers, generic names, effective date, 'indications and usage' text.

Input:  the set of NDA/BLA application numbers, from 05_fda_overlay.py (written to cache/fda/needed_apps.json)
Output: cache/fda/labels_subset.json   {application_number: [{effective_time, set_id, generic_name, indications}]}

Needs ijson. Run: <python with ijson> revision/item-04/code/05a_fda_labels.py
"""
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import ijson

FDA_DIR = Path(__file__).resolve().parents[1] / 'cache' / 'fda'


def main():
    apps = set(json.loads((FDA_DIR / 'needed_apps.json').read_text()))
    idx = json.loads((FDA_DIR / 'download.json').read_text())['results']['drug']['label']
    out, n_seen = {}, 0
    for p in idx['partitions']:
        url = p['file']
        z = FDA_DIR / Path(url).name
        t0 = time.time()
        urllib.request.urlretrieve(url, z)
        with zipfile.ZipFile(z) as zf:
            with zf.open(zf.namelist()[0]) as f:
                for lab in ijson.items(f, 'results.item'):
                    n_seen += 1
                    of = lab.get('openfda') or {}
                    hit = apps.intersection(of.get('application_number') or [])
                    if not hit:
                        continue
                    rec = {'effective_time': lab.get('effective_time', ''), 'set_id': lab.get('set_id', ''),
                           'generic_name': of.get('generic_name') or [],
                           'indications': ' '.join(lab.get('indications_and_usage') or [])}
                    for a in hit:
                        out.setdefault(a, []).append(rec)
        z.unlink()
        print(f'{Path(url).name}: {time.time() - t0:.0f}s; labels seen {n_seen:,}; applications found {len(out):,}',
              flush=True)
    (FDA_DIR / 'labels_subset.json').write_text(json.dumps({'export_date': idx['export_date'], 'labels': out}))
    print(f'done: {len(out):,} of {len(apps):,} applications have a label (export {idx["export_date"]})')


if __name__ == '__main__':
    sys.exit(main())
