"""Isolated identity geometry, and whether external stability predicts transfer inside the original network."""
from p4551_base import *
from p4551_measure import sets,parts,add,ARMS
from p4550_identity import evaluate
def single(p,z):
    # Unpack isolated spans for two registers and both targets. Duplicated order rows never become observations.
    subjects={};loc=0;source=z['single'];n=len(p['items'])
    for i,v in enumerate(p['items']):
        for j in [0,1,4,5]:
            row=p['styles']['alone'][i*8+j];x=row['pos'][4];y=row['pos'][6]
            amt=y-x;s=v['subj'][j%2],1-j//4
            raw=source[loc:loc+amt];loc+=amt
            require(np.array_equal(raw[0,0],raw[0,1]),'first causal piece')
            if s in subjects:require(np.array_equal(subjects[s],raw),'same donor')
            else:subjects[s]=raw
    require(len(subjects)==468 and loc==len(source),'donors')
    return subjects
def run(d,store):
    p=roster();items=p['items'];n=len(items)
    z=np.load(D/'native/local/field.npz');subjects=single(p,z)
    ids=np.array(sorted({k[0]for k in subjects}))
    _,docs,pool=meta()
    f0=ROOT31/'span0.npy';require(sha(f0)==read(ROOT31/'index.json')['files'][f0.name],'prior input')
    offset=np.cumsum([0]+[m['pos'][0]-m['start']+1 for m in docs])
    mem=np.memmap(f0,mode='r',shape=(offset[-1],5120),offset=128,dtype='<u2')
    vec=[]
    for s in ids:
        for r in [0,1]:
            val=unpack(subjects[s,r]);j=pool['U'][s,r,0]
            emb=unpack(mem[offset[j]:offset[j+1]])
            require(len(emb)==len(val),'tokenization')
            clean=val[:,0];cut=val[:,1];diff=clean-cut
            vec.append([emb.mean(0),clean.mean(0),cut.mean(0),diff.mean(0),clean[-1],cut[-1],diff[-1]])
    V=unit(np.array(vec).reshape(len(ids),2,7,-1));del vec
    g=pool['gen'][ids];f=pool['family'][ids];labels=pool['gold'][ids]
    same=g[:,None]==g;mask=same.sum(1)>1
    lookup=[];pair=[];packed={'ids':ids}
    cand=np.searchsorted(ids,np.asarray([v['subj']for v in items]))
    for j,part in enumerate(['input','intact','cut','change','end','endCut','endChange']):
        mat=V[:,1,j]@V[:,0,j].T
        a,b=cand.T
        contrast=mat[a,a]+mat[b,b]-mat[a,b]-mat[b,a]
        packed[part]=contrast
        for tag,m,agg in sets(items):
            gain=score49(contrast[m])-score49(packed.get('cut',contrast)[m])
            pair.append(add(dict(**tag,part=part),agg,dict(paired=score49(contrast[m]),similarity=contrast[m]/2,vsCut=gain)if j>=2 else dict(paired=score49(contrast[m]),similarity=contrast[m]/2,vsCut=np.zeros(m.sum())),{}))
            if j<2:
                for k in ['vsCut','vsCutLo','vsCutHi']:pair[-1][k]=''
        for name,m in [('all',same),('same',same&(labels[:,None]==labels))]:
            ok=m.sum(1)>1
            hit=np.stack([evaluate(x[:,:,None],m)for x in [mat,mat.T]],1)
            packed[name+part]=hit
            both=hit[ok,:,1].all(1)
            lookup.append(summary49(dict(sample=name,part=part,n=int(ok.sum()),species=int(both.sum()),genera=len(set(g[ok])),families=len(set(f[ok]))),group(f[ok],g[ok]),
                dict(reg0=hit[ok,0,0],reg1=hit[ok,1,0],both=both,base=1/m[ok].sum(1),vsInput=both.astype(float)-packed[name+'input'][ok,:,1].all(1))))
    s,fp,L,M=parts(z,n);score=center(s[...,:11])
    loss=sq(score-score[...,:1,:]).mean(2)
    dose=z['dose'].astype(float).reshape(n,2,2,2,4,5)
    require(np.min(dose[...,2:4])>0 and np.min(dose[...,1])>0,'dose')
    cos=(dose[...,4]/np.sqrt(dose[...,2]*dose[...,3])).mean(2)
    rel=dose[...,2]/dose[...,3]
    dgap=np.abs(rel[...,0::2]/rel[...,1::2]-1)
    print('max pair squared dose relative gap',dgap.max(),'donor scale',dose[...,1].min(),dose[...,1].max())
    require(dgap.max()<.025,'dose')
    stat=[];flag=np.array([v['flags']['full']for v in items])
    for tag,m,agg in sets(items):
        for r in [0,1]:
            q=cos[m,r];ec=loss[m,r,:,1]
            for i,arm in enumerate(['S','X']):
                a=ARMS.index(arm);err=loss[m,r,:,a];wrong=loss[m,r,:,a+1]
                out=dict(**tag,reg=r,arm=arm)
                sm=dict(alignment=q[:,:,2*i].mean(1),wrong=q[:,:,2*i+1].mean(1),gap=(q[:,:,2*i]-q[:,:,2*i+1]).mean(1),win=score49(wrong-err).mean(1))
                add(out,agg,sm,dict(gain=((ec-err).mean(1),ec.mean(1)),benefit=((wrong-err).mean(1),ec.mean(1))))
                stat.append(out)
    # Within mixed pairs, stable minus other. Use per-query outcomes, not the pair contrast shared by both.
    mixed=[]
    for tag,m,agg in sets(items,False):
        use=m&(flag.sum(1)==1)
        if use.sum()<5:continue
        rows=[items[i]for i in np.flatnonzero(use)];agg=group49(rows)
        for r in [0,1]:
            j=ARMS.index('X');fl=flag[use]
            def gap(a):return a[fl]-a[~fl]
            co=cos[use,r];e=loss[use,r];delta=e[:,:,j+1]-e[:,:,j]
            selection=(L[use,r,:,:,:,0]*np.array([[1,-1],[-1,1]])[None,:,:,None]).mean(1)
            qgap=score49(selection[:,:,j])-score49(selection[:,:,j+1])
            mixed.append(summary49(dict(group=tag['group'],**meta49(rows),reg=r),agg,dict(
                cosGap=gap(co[:,:,2]-co[:,:,3]),winGap=gap(score49(delta)),attGap=gap(qgap),
                stableWin=score49(delta)[fl],otherWin=score49(delta)[~fl])))
    for name,rows in [('lookup',lookup),('pairs',pair),('transfer',stat),('mixed',mixed)]:check41(d,name+'.csv',rows,store)
    pack(d,'isolated.npz',dict(**packed,cos=cos,errors=loss),store)
if __name__=='__main__':
    spec=dict(SPEC,additional='Isolated h12 clean, cut, integrated shift matched on new target-only template. Raw cosine same genus in tested subset only. Distinguish assignment and actual retrieval. Compare correct vs wrong paired squared dose discrepancy <.025. Mixed pairs use old 124 fixed group, matched within pair, no independent confirmation. No label access in predictors.')
    calc(protocol('identity',spec,['native','measure','identity'],['native','roster']),run)
