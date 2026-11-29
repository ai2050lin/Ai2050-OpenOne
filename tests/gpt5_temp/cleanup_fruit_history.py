"""Remove only verified empty scratch directories for these completed runs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import OUT,read
from deploy.test_archive_client import save

def clean(work):
    assert len(work)==3 and all(p.parent.resolve()==(OUT.parent/'routine-work').resolve() for p in work)
    for tag in ('material','behavior','discovery','reserve'):
        ack=read(OUT/('closeout-'+tag+'.json'));assert not ack['missing'] and ack['items']>0
    candidates=[p/n for p in work for n in ('browser-tmp','qa-tmp','tmp/torchinductor_Admin','tmp')]+[OUT/'qa-tmp']
    removed=[];kept=[]
    save(OUT/'cleanup-plan.json',dict(scope='Owned empty test/browser scratch directories only',candidates=[p.relative_to(ROOT).as_posix() for p in candidates]))
    for p in candidates:
        if p.exists():
            assert p==p.resolve(strict=True) and p.is_relative_to(ROOT/'tests/gpt5/result')
            if any(p.iterdir()):kept.append(p.relative_to(ROOT).as_posix());continue
            p.rmdir();removed.append(p.relative_to(ROOT).as_posix())
    save(OUT/'cleanup.json',dict(removed_empty=removed,retained_nonempty=kept,file_bytes_removed=0,retained='Verified raw fields, frozen materials, reports, scripts, actual inputs, per-case references, receipts, source tables, replay assets and query indexes.'))
if __name__=='__main__':clean([Path(s).resolve(strict=True) for s in sys.argv[1:]])
