"""Remove only early QA copies after both formal runs and final replay checks were verified."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from produce_state_sources import OUT
from produce_state_index import read
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

def clean(w,ew):
    confirmed=read(OUT/'closeout.json');assert not any(v['missing'] for v in confirmed.values())
    smoke=(OUT/'replay-smoke').resolve(strict=True);assert smoke.parent==OUT.resolve(strict=True)
    known={'protocol.json','questions.jsonl','case_results.jsonl','calibration-0-B39.npz','paired-state-3d.html','paired-browser.json'}
    assert {p.name for p in smoke.iterdir() if p.is_file()}==known
    assert file_sha(smoke/'calibration-0-B39.npz')==file_sha(w/'calibration-0-B39.npz')
    assert (w/'paired-state-3d.html').is_file() and read(OUT/'paired-browser.json')['full']==read(OUT/'paired-browser.json')['group']
    removed=sum((smoke/name).stat().st_size for name in known)
    for name in known:
        p=(smoke/name).resolve(strict=True);assert p.is_relative_to(smoke);p.unlink()
    records=[]
    for p in (smoke/'browser-tmp',smoke,OUT/'browser-tmp',OUT/'qa-tmp',w/'tmp/torchinductor_Admin',w/'tmp',ew/'tmp'):
        if p.exists() and not any(p.iterdir()):
            target=p.resolve(strict=True)
            assert target.is_relative_to(ROOT/'tests/gpt5/result') and target==p and target not in (w,ew,OUT)
            target.rmdir();records.append(target.relative_to(ROOT).as_posix())
    save(OUT/'cleanup.json',dict(bytes_freed=removed,empty_directories=records,scope='Reconstructible early replay and browser smoke copies only; original weights, source records, trial data, full BF16 fields and server packages retained.'))
    print(removed)

if __name__=='__main__':clean(*(Path(p).resolve(strict=True) for p in sys.argv[1:3]))
