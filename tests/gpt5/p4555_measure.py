"""Blind-to-outcomes selection; compare same-block writes and natural behavior separately."""
from p4555_base import *
from p4555_survey import WINDOWS,NAMES
def strata(recs):
    main=np.array([v['part']=='main'for v in recs])
    same=np.array([v['same']for v in recs])
    eq=np.array([all(v['equal'])for v in recs])
    eq0=np.array([v['equal'][0]and v['equal'][2]for v in recs])
    eq1=np.array([v['equal'][1]and v['equal'][2]for v in recs])
    eqc=np.array([v['equal'][2]for v in recs])
    for key,m in dict(main=main,same=main&same,diff=main&~same,eq0=main&eq0,eq1=main&eq1,eqC=main&eqc,assay=np.array([v['part']=='assay'for v in recs])).items():
        if not m.any():continue
        v=[recs[i]for i in np.flatnonzero(m)]
        tag=dict(group=key,**meta49(v))
        if key=='assay':tag.update(genera='',families='')
        yield tag,m,(None if key=='assay'or tag['families']<4 else group49(v))
def masks():
    hs=read(D/'freeze/local/heads.json')
    out=dict(all=np.ones((40,40),bool))
    for key in ['H','J']:
        out[key]=np.zeros((40,40),bool)
        for l,v in enumerate(hs):out[key][l,v[key]]=True
    return out
def average(head,mask,lo,hi):
    return head[:,:,lo:hi][:,:,mask[lo:hi]].mean(2)
def run(d,store):
    recs=panel()['recs'];n=len(recs);mask=masks()
    z=field('survey');y=z['score'][...,:11].astype(float)
    top=classify(y);truth=np.array([v['gold']for v in recs]);hit=top==truth[:,None,None,None,:]
    x=center(y);delta=x[...,0,:]-x[...,1,:]
    link=dot(unit(delta[:,:,:,0]),unit(delta[:,:,:,1]))
    affinity=z['head'].astype(float)
    sets=list(strata(recs))
    old=np.load(SRC53/'natural/local/field.npz')['alone'][:,:11].astype(float).reshape(-1,3,2,11)
    lookup={b['id']:i for i,b in enumerate(roster53()['bank'])}
    ab=np.array([[lookup[x]for x in r['subj']]for r in recs])
    solo=classify(old[ab]);reliable=solo==truth[:,:,None,None]
    clean=(reliable[:,:,:2].all((1,3)) & reliable[:,:,2].all((1,2))[:,None])
    hist=[];rows=[];raw=[]
    for tag,m,agg in sets:
        for r in [0,1]:
            a=hit[m,r];s=link[m,r]
            t=dict(**tag,reg=r,commonHits=int(a[:,:,0].sum()),scienceHits=int(a[:,:,1].sum()),all8=int(a.all((1,2,3)).sum()),all16=int(hit[m].all((1,2,3,4)).sum()),
              soloBoth=int(clean[m,r].sum()),soloPass=int((clean[m,r]&a.all((1,2,3))).sum()))
            hist.append(add(t,agg,dict(sign=score49(s).mean(1),cos=s.mean(1),consistent=(s>0).all(1)),{}))
    for lo,hi in WINDOWS+[(12,36)]:
        base={key:average(affinity,h,lo,hi)for key,h in mask.items()}
        for tag,m,agg in sets:
            for r,j,k in [(r,j,k)for r in range(2) for j in range(3)for k in mask]:
                v=base[k][m,r,j];ctrl=base['J'][m,r,j]
                rows.append(add(dict(**tag,reg=r,lo=lo,hi=hi,kind=NAMES[j],subset=k),agg,dict(cos=v[:,0],cross=v[:,1],gap=v[:,1]-ctrl[:,1],pos=score49(v[:,1]),energy=v[:,2:4].mean(1)),{}))
    for i,r in np.ndindex(n,2):
        raw.append(dict(i=i,reg=r,part=recs[i]['part'],original=recs[i]['original'],code=recs[i]['code'],gold=truth[i].tolist(),top=top[i,r].tolist(),solo=solo[i].tolist(),dot=link[i,r].tolist()))
    for k,arr in [('natural',hist),('head',rows),('cases',raw)]:check41(d,k+'.csv',arr,store)
    pack(d,'signals.npz',dict(contrast=delta,gold=truth,top=top,solo=solo),store)
if __name__=='__main__':
    calc(protocol('measure',dict(SPEC,analysis="A-B per-head U contrast cosine vs other order, report frozen H and matched J, equal heads; pooled B12..35 primary; do not call above zero by itself an identity effect. 11-group behavior both actual and old isolated; separate every-form check. eq0 and eq1 are register-specific equal token counts for A and B in both cue forms."),['measure','survey'],['panel','survey','freeze']),run)
