"""Reconstruct core endpoints directly from row IDs, without the scorer or torch."""
from pathlib import Path
import hashlib,json,time
from collections import defaultdict
import numpy as np
from p4631_base import check_write
root=Path(__file__).resolve().parent.parent.parent
base=root/'tests/gpt5/result/p4631'
def load(f):return json.loads((base/f).read_text('utf-8'))
def sha(f):
    with open(f,'rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def main():
    d=load('design.json')
    v=load('results.json')
    for stage in ['early1','fit2','test1','rescue1']:
        for k,h in load(stage+'/done.json').items():assert sha(base/stage/k)==h
    for k,h in load('lock.json').items():assert sha(base/k)==h
    assert (base/'lock.json').stat().st_mtime<(base/'test1/plan.json').stat().st_mtime
    assert sha(base/'fit1/source.txt')==load('fit1/plan.json')['scripts']['p4631_late.py']
    for s in ['fit2','test1','rescue1']:
        for k in ['p4631_base.py','p4631_early.py','p4631_late.py','p4631_predict.py','p4631_rescue.py']:
            assert sha(base.parent.parent/k)==load(s+'/plan.json')['scripts'][k]
    y=np.load(base/'test1/y.npy').astype(float)
    ix=load('test1/audit.json')['ix']
    z=np.load(base/'rescue1/y.npy').astype(float)
    ri=load('rescue1/audit.json')['ix']
    assert max(abs(z[i]-y[j,[ix.index(k) for k in ri]]).max()for i,j in [(0,0),(1,1),(9,0)])<.002
    pairs=d['pairs']
    row=d['rows']
    assert len(set(r['text']for r in row))==len(row)
    obs=defaultdict(list)
    fre=np.load(base/'forecast.npz')['d14'][1].astype(float)
    sse=np.zeros(2)
    for a in range(0,len(ix),2):
        u=row[ix[a]];w=row[ix[a+1]]
        assert u['side']==0 and w['side']==1 and all(u[k]==w[k]for k in ['form','pair','k','pre'])
        p=pairs[u['pair']]
        if u['k'] or p['panel']=='protect':continue
        if not u['form']:
            i,j=[o['truth']for o in p['objects']]
            obs[p['group']].append((y[:,a,i]-y[:,a,j]+y[:,a+1,j]-y[:,a+1,i])/2)
        if p['panel']=='dual':
            r=y[:,a,1]-y[:,a+1,1]-y[:,a,9]+y[:,a+1,9]
            t=fre[u['pair'],u['form'],u['pre'],0]
            err=r-t[:,1]+t[:,9]
            sse+=[sum((err[1:]-err[0])**2),sum((r[1:]-r[0])**2)]
    means=np.mean([np.mean(t,0)for t in obs.values()],0)
    # Same causal contrasts with sign counts and explicit common/difference energy.
    extra={}
    for task,panels,sl in [(0,['single','dual'],slice(11)),(2,['order'],slice(11,13)),(3,['type'],slice(13,15))]:
        sel=[i for i,k in enumerate(ix) if row[k]['k']==task and row[k]['form']==0 and pairs[row[k]['pair']]['panel'] in panels]
        groups=defaultdict(list)
        for j in range(0,len(sel),4):
            g=pairs[row[ix[sel[j]]]['pair']]['group']
            a=y[:,sel[j:j+4],sl].reshape(8,2,2,-1)
            a-=a.mean(-1,keepdims=True)
            ab=a[:,:,0]-a[:,:,1]
            n=(a[6]-a[7])
            e=np.mean((ab-ab[0])**2,axis=(1,2))
            common=np.mean(n.mean(1)**2)
            diff=np.mean((n[:,0]-n[:,1])**2)/4
            assert abs(common+diff-np.mean(n**2))<1e-10
            groups[g].append([e[4]-e[2],common,diff])
        mat=np.stack([np.mean(m,axis=0)for m in groups.values()])
        z=mat.mean(0)
        extra[task]=dict(positive=int(sum(mat[:,0]>0)),groups=len(groups),V_minus_K=float(z[0]),share=float(z[1]/sum(z[1:])),minleave=float(((mat.sum(0)-mat)/(len(mat)-1))[:,0].min()))
    print(extra)
    gain=1-sse[0]/sse[1]
    assert abs(gain-v['prediction']['0/1/14']['signed']['gain'][0])<1e-6
    assert abs(means-np.array(v['test1']['flower']['S'])[:,0]).max()<1e-6
    check_write(base,1<<20)
    rec=dict(when=time.strftime('%F %T'),score=means.tolist(),forecast=gain,groups=len(obs),items=len(ix),rescue=len(ri),extra=extra)
    print(rec)
    (base/'audit.json').write_text(json.dumps(rec,indent=2),'utf-8')
if __name__=='__main__':main()
