"""Consolidate traceable, local-only group and intervention records."""
from p4723_score import *
def main():
    check_write(R,1<<28)
    info={}
    with (R/'atlas.csv').open('w',newline='') as f,(R/'transfer.csv').open('w',newline='') as g:
        c=csv.writer(f);b=csv.writer(g)
        c.writerow(['model','index','genus','ending','layer','source','target','hidden_after','attention','gate','up','product','mlp'])
        b.writerow(['model','source','target','ending','ko','full','half','fixed','embedding','hs8','hs14','negative_hs14'])
        for t in MODELS:
            p=R/t
            for name,h in read(p/'done.json').items():assert sha(p/name)==h
            q=read(p/'results.json');z=q['depth']['z'];gain=q['gain']
            assert len((p/'case_results.jsonl').read_text().splitlines())==5408
            audit=read(p/'readback.json')
            assert max(v for k,v in audit['checks'].items()if k!='hs14_format_mad')<.005
            info[t]=dict(model=describe(t),rows=5408,exact=z['exact'],minimum=z['minimum'],rebound=[v[2]for v in z['contrast']],dynamic=gain['passed'],gate=gain['test'],behavior=q['behavior'])
            x=np.load(p/'natural.npz')
            fields=[x['hs'],x['att'],*x['gate_up_mlp'].transpose(1,0,2,3,4,5)[:2],x['z'],x['gate_up_mlp'][:,2]]
            data=np.stack(fields,-1)
            assert np.isfinite(data).all()
            for i in range(m):
                for j,ending in enumerate(F):
                    for a,u in zip(*oo):
                        for k,v in enumerate(data[:,i,j,a,u]):
                            c.writerow([t,i,pairs[i]['g'],ending,k,T[a],T[u],*v])
            for mat,(u,a) in zip(gain['scores'],[(u,a)for a in range(4)for u in range(4)if u!=a]):
                for j,ending in enumerate(F):b.writerow([t,T[u],T[a],ending,*np.array(mat)[:,j]])
    write(R/'conclusion.json',dict(phase=4723,scope='offline, held out by genus from P4722 only',independent_genera=m,observations=16224,models=info))
    assert sum(1 for _ in (R/'atlas.csv').open())==1+112*m*12
    assert sum(1 for _ in (R/'transfer.csv').open())==73
    files=[*R.rglob('*'),*R.parent.parent.glob('p4723*.py')]
    dig={str(p.relative_to(ROOT)):sha(p)for p in files if p.is_file()and p!=R/'final.json'}
    write(R/'final.json',dig)
    assert all(sha(ROOT/n)==h for n,h in read(R/'final.json').items())
    print('manifest',len(dig),sha(R/'final.json'))
if __name__=='__main__':main()
