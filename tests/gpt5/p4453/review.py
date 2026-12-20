"""P4453 reporting audit. Checks archived historical ID lists and the two linked local reports."""
import b34 as b
from p4443_restore import BASE,ROOT,need,read,freeze,file_sha,digest,check_write
import csv
import numpy as np
from pathlib import Path


def main():
    check_write(b.OUT,2**20)
    index=read(BASE/'p4453/status.json')
    need(all(file_sha(ROOT/f)==sha for f,sha in index['checksums'].items()),'main hashes')
    before=BASE/'routine-work/run-zun81ecs'
    protocol=read(before/'protocol.json')
    need(digest(protocol)==read(before/'server-receipt.json')['plan_sha256'],'P3771 protocol')
    units=protocol['analysis']['selection']['units']
    chosen=sorted(set(units['gp']+units['g5']))
    need(len(chosen)==51 and chosen==read(BASE/'p4438/paired/conclusion.json')['units']
         ==read(b.parent.SRC/'questions.json')['design']['units'],'unit drift')
    need(9998 in units['gp'] and 9998 in units['g5'],'legacy pool')
    idx=read(b.DEST/'index.json')
    need(file_sha(b.DEST/'index.json')=='2f16e89284aa9ee63207f523952c4ec37c40ad40c11359be6be10d0f999a5598'
         and idx['code']==file_sha(b.CODE) and idx['hashes']==b.hashes(),'B34 output')
    rng=np.random.default_rng(4453)
    for j in range(10):
        z,w,c=rng.integers(-20,21,size=(4,3)),rng.integers(-30,31,size=(5,3)),rng.integers(-5,6,size=5)
        x,_,_=b.products(z,w,c,0.5)
        expected=[[0.5*c[k]*w[k,m]*sum(sign*z[l,m] for l,sign in enumerate([1,-1,-1,1])) for m in range(3)] for k in range(5)]
        need(np.array_equal(x,expected),'scalar fixture')
    table=read(b.DEST/'conclusion.json')
    led=read(b.parent.DEST/'conclusion.json')['conditions']
    with (b.DEST/'units.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    need(len(rows)==408,'51 x 8')
    with np.load(b.DEST/'scalars.npz',allow_pickle=False) as f:
        for name,t in table['conditions'].items():
            key,pair=name[:4],name[5:]
            need(t['block']==led[key]['examples'][pair]['by_boundary'][35],'block routing')
            a=f[name]
            selected=[r for r in rows if r['form_order']==key and r['pair']==pair]
            need(a.shape==(5120,51) and [int(r['unit']) for r in selected]==chosen,'matrix indexing')
            v=np.asarray([float(r['signed_contribution']) for r in selected])
            need(np.allclose(v,a.sum(axis=0),atol=1e-10,rtol=0) and abs(a.sum()-t['total'])<1e-9,'column closure')
            need(t['peak_unit']==chosen[np.argmax(abs(v))] and
                 a[t['peak_row'],chosen.index(t['peak_column'])]==t['peak_scalar_value'],'peak')
    result=dict(scope='Local, no registration or independent replication. P4453 and conditional P4453 B34.',
        primary_index=file_sha(BASE/'p4453/status.json'),b34_index=file_sha(b.DEST/'index.json'),
        audit_code=file_sha(Path(__file__).resolve()),unit_pool_source=digest(protocol),
        original_count=len(units['gp']+units['g5']),unique=len(chosen),unit_9998_in_both=True,
        scalar_fixtures=10,total_ledger_entries=8*5120*51,units_csv_rows=len(rows),
        matching_hashes=len(index['checksums']),same_machine=True)
    freeze(b.OUT/'verification.json',result)
    print(result)


if __name__=='__main__':main()
