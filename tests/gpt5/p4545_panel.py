"""Verify the expanded panel against original positions and color endpoints."""
from p4545_base import *
def run(d,store):
    X,ix,u,j,ids,start,end,tok,before,same=roster45();m=X['meta']
    seq=np.arange(len(ids)).reshape(726,2,2,2)
    raw=np.flatnonzero(same);old=np.load(SRC44/'routes/local/intervene.npz')
    p=np.load(SRC/'chain/local/chain.npz')
    require(np.array_equal(old['raw'][:-4],raw)and np.array_equal(old['native'][:,:2],p['native'][:,:2]),'anchors')
    delta=before.any(1)
    left=np.cumsum(before,axis=1)
    common=((left>0)&~before&(np.arange(64)<end[:,None])).any(1)
    rows=[]
    for pool,sel in [('primary',seq[:413]),('same',seq[413:])]:
        for r in [0,1]:
            a=sel[:,r,0,0];s=sel[:,1-r,0,0]
            b=delta[a]&delta[s]
            require((delta[sel[:,r]]==delta[a,None,None]).all(),'same prefix')
            row=dict(pool=pool,reg=r,pairs=len(a),sameEnd=int(same[a].sum()),before=int(delta[a].sum()),sameAfter=int(common[a].sum()),
                both=int(b.sum()),bothEnd=int((same[a]&same[s]).sum()),bothC=int((common[a]&common[s]).sum()),
                genera=len(set(m['genus'][ix[a[b]]])),families=len(set(m['family'][ix[a[b]]])),species=len(set(m['subject'][ix[sel[b].ravel()]])))
            rows.append(row)
    check41(d,'panel.csv',rows,store)
    pack(d,'ids.npz',dict(ix=ix,ids=ids,start=start,end=end,tok=tok,before=before,same=same,common=common),store)
    print(rows)
if __name__=='__main__':
    calc(protocol('panel',dict(SCOPE45,question='Check real old cohorts and design power; new head-level K,V and MLP interventions absent from previous data.'),['panel']),run)
