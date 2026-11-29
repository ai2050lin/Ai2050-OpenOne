"""Independent numerical and catalogue readback for the frozen ANWC study."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from io import StringIO
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

OUT = Path(__file__).resolve().parents[2] / 'tests/gpt5/result/egg_clutch_identity_v1'


def load_rows(name):
    return [json.loads(line) for line in (OUT / name).read_text('utf8').splitlines()]


def review():
    cases = load_rows('case_results.jsonl')
    scans = {r['file']: r for r in load_rows('scans.jsonl')}
    lots = {r['id']: r for r in cases if r['kind'] == 'lot'}
    photos = {int(r['id']): r for r in cases if r['kind'] == 'photo'}
    curves = defaultdict(lambda: defaultdict(list))
    residuals, over, below, sizes = [], 0, 0, set()
    with ZipFile(OUT / 'cleaned-ttt-spec-files.zip') as archive:
        names = [n for n in archive.namelist() if n.lower().endswith('.ttt')]
        assert set(names) == set(scans)
        for name in names:
            blob = archive.read(name)
            assert hashlib.sha256(blob).hexdigest() == scans[name]['raw_sha']
            data = list(csv.reader(StringIO(blob.decode('latin1')), delimiter=';'))[7:]
            wavelengths, dark, reference, sample, published = np.array(
                [[float(x) for x in row] for row in data if row], dtype=float).T
            sizes.add(len(wavelengths))
            compare = (wavelengths >= 400) & (wavelengths <= 700) & (abs(reference-dark) > 1)
            errors = abs(published[compare] - 100 * (sample-dark)[compare] / (reference-dark)[compare])
            residuals.append(float(np.median(errors)))
            y = np.interp(range(400,701), wavelengths, published)
            over += int(max(y) > 100)
            below += int(min(y) < 0)
            stem = Path(name).stem
            curves[stem[:6]][stem[6]].append(y)
    worst = 0
    for lot, eggs in curves.items():
        assert all(len(v) == 3 for v in eggs.values())
        spectrum = np.stack([np.stack(v).mean(axis=0) for v in eggs.values()]).mean(axis=0)
        worst = max(worst, float(np.max(abs(spectrum - lots[lot]['spectrum']))))
    assert worst < 1e-12

    workbook = load_workbook(OUT / 'EvocolData.xlsx', data_only=True, read_only=True)
    try:
        seen = set()
        for row_id, row in enumerate(workbook['EggData'].values, 1):
            if row_id not in photos:
                continue
            rgb = [float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None for v in row[15:18]]
            assert rgb == photos[row_id]['rgb']
            assert not row[1] and row[0].strip() == photos[row_id]['taxon']
            seen.add(row_id)
        assert seen == set(photos)
    finally:
        workbook.close()
    supp = load_workbook(OUT / 'SuppMattEvoCol.xlsx', data_only=True, read_only=True)
    try:
        ids = {str(r[1]).strip() for r in list(supp['SM1'].values)[1:] if r[1]}
        assert ids == {v for v,r in lots.items() if r['sm_rows']}
    finally:
        supp.close()
    comparisons = json.loads((OUT / 'comparisons.json').read_text('utf8'))
    families = defaultdict(lambda: defaultdict(list))
    shape = {}
    for r in comparisons:
        t, own, rival = [lots[r[k]] for k in ('lot','own','rival')]
        assert t['role'] == 'held' and own['role'] == rival['role'] == 'support'
        assert t['family'] == own['family'] == rival['family']
        assert t['taxon'] == own['taxon'] != rival['taxon']
        assert t['site'] not in (own['site'],rival['site']) and min(r['own_km'],r['rival_km']) >= 10
        y, a, b = [np.asarray(x['spectrum']) for x in (t,own,rival)]
        delta = np.linalg.norm(b-y)/len(y)**0.5 - np.linalg.norm(a-y)/len(y)**0.5
        assert abs(delta - r['improvement']) < 1e-10
        if r['fold'] == 'confirm':
            families[r['family']][r['taxon']].append(delta)
            y, a, b = [v/v.mean() for v in (y,a,b)]
            shape[t['id']] = float((np.linalg.norm(b-y)-np.linalg.norm(a-y))/len(y)**0.5)
    frozen = json.loads((OUT / 'conclusion.json').read_text('utf8'))
    avg = mean(mean(mean(x) for x in species.values()) for species in families.values())
    assert abs(avg - frozen['stats']['confirm']['overall']['improvement']) < 1e-10
    photographed = defaultdict(lambda: defaultdict(set))
    located = defaultdict(lambda: defaultdict(set))
    for r in lots.values():
        if r['sm_rows'] and r['taxon'] and r['family'] and r['photo_file']:
            photographed[r['family']][r['taxon']].add(r['id'])
            if r['site']:
                located[r['family']][r['taxon']].add(tuple(r['site']))
    def capacity(groups):
        return sum(sum(len(sites)>=2 for sites in taxa.values())>=2 for taxa in groups.values())
    assert all(r['model_measured'] is False for r in cases)
    values = dict(cases=len(cases), scans=len(names), detector_counts=sorted(sizes), lots=len(curves),
                  verified_spectral_values=len(curves)*301, max_error=worst, camera_rows=len(photos),
                  sm1_unique_lots=len(ids), above_100=over, below_zero=below,
                  calibration_median=float(np.median(residuals)), calibration_p95=float(np.quantile(residuals,.95)),
                  family_mean=avg, eligible_photo_families_upper=capacity(located),
                  ignoring_site_photo_families_upper=capacity(photographed),
                  exploratory_mean_normalized_delta=shape, qwen=0)
    (OUT/'validation.json').write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(values, ensure_ascii=False))


if __name__ == '__main__':
    review()
