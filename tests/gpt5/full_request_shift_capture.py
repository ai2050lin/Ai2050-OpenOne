"""Use the frozen 8x80 runner twice with an independently sealed forecast in between."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import shutil
from unittest.mock import patch
from full_request_shift import D, ENTRY, ROOT, read, save, lines, file_sha, checked_dir, digest
from full_request_shift_score import fit, forecast, validate_arm, evaluate

def run_arm(arm):
    import neutral_request_collect as capture
    import unaided_colour_run as native
    folder=checked_dir(D/arm,3*2**30,operation='依次采集 '+arm+' 原题')
    if (folder/'vocab.json').is_file():
        validate_arm(arm);return
    if arm=='color':
        seal=read(D/'forecast-seal.json')
        assert seal['no_colour_capture'] and file_sha(D/'forecast.npz')==seal['sha256']
        if not (folder/'opened.json').exists():
            save(folder/'opened.json',dict(utc=datetime.now(timezone.utc).isoformat(),forecast=seal['sha256']))
    for name in ('protocol.json','preflight.json','registration.json','questions.jsonl'):
        shutil.copyfile(D/name,folder/name)
    def arm_rows(path):
        rows=lines(path)
        if path==folder/'questions.jsonl':return [q for q in rows if q['arm']==arm]
        return rows
    with patch.object(capture,'D',folder),patch.object(capture,'lines',arm_rows),patch.object(native,'lines',arm_rows):
        capture.collect(ENTRY)
    validate_arm(arm)

def run():
    plan=read(D/'protocol.json')
    assert digest(plan)==read(D/'preflight.json')['plan_sha256'] and file_sha(ENTRY)==plan['entrypoint_sha256']
    for name,h in plan['analysis']['selection']['dependencies'].items():
        assert file_sha(ROOT/name if '/' in name else ENTRY.with_name(name))==h
    assert file_sha(D/'material.json')==plan['analysis']['selection']['material']
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Fit 53 open families. Native progress is written to word/output.log and color/output.log.',flush=True)
        fit();run_arm('word');forecast()
        print('Sealed 42 full-vocabulary forecasts before opening colour arm.',read(D/'forecast-seal.json')['sha256'],flush=True)
        run_arm('color');evaluate()
