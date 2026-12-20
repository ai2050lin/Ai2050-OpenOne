"""Post-hoc controls for P4514. Tie strata and conditional color pair ranking."""
from p4514_color import *
from p4514_match import MATCH,signs
from p4514_predict import UP
CTRL=BASE14/'controls'
C14=dict(goal='Sensitivity after match, color and predict were inspected. No new material. Control fixed output-color preference and family structure. Never an independent test or a storage or intervention claim.',
    ties='Retain exactly the trigram baseline ties. Recompute 410 simultaneous matched direction statistics, 10000 family sign flips and mean-embedding comparison. Keep previous descriptive winner and stricter no shared trigram diagnostic. Require max p<.05 and paired gain lower>0 all 3 frames above mean static embedding. No selection on these cases afterwards.',
    groups='Recompute 5-color macro for colors supported in more than one family. Do not remove other choices at prediction. Show six-of-six reference correctness by source tag count, label and register.',
    relative='Inside a botanical family, compare two genera with different flower colors. In a fixed frame and register, average over the 2 species of each genus. Score .5 for ties, 1 if the joint sum under the true assignment exceeds that with swapped colors. Candidate colors known only for scoring. Average within family then equally over families. 69 comparisons but 10 independent family clusters at most. Repeat after excluding names with an English color substring or conflict. Also show cross-family average as descriptive only.',
    scale='Read out 11 scores identically to color. Compare name-only, part, flower endpoint and flower minus fruit score at the endpoint. All layers, six panels. Contrast of scores removes fixed color offset, difference across organs additionally removes effects independent of organ on this scale. Fruit has no truth. Exact 2^10 family sign-flip max on centered family performance averaged over panels, 164 candidates. Diagnostic symmetry assumption only. Check all 6 panels >=.65 and corrected p<.05 three consecutive layers. Check excess over name at same layer and flower minus fruit separately; never reclassify an effect as an address.')
def csv14(root,name='cases.csv'):
    with (root/'local'/name).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def tied(g,f):
    data=csv14(MATCH)
    mat=lambda key:np.array([float(r[key]) for r in data]).reshape(410,85)
    sel=signs(mat('letters')[0])==0
    need(sum(sel)==47,'trigram ties')
    s=spell14(g)['letters']
    blank=~((s[:,:,0].sum(1)*s[:,:,1].sum(1)).sum(1)>0)
    need(not (blank&~sel).any(),'trigram shared')
    values=signs(np.stack([mat(k) for k in FS],1))
    w=values[:,:,sel].mean(1);tr=f[sel]
    _,id=np.unique(tr,return_inverse=True)
    flip=np.random.default_rng(4514).choice([-1.,1.],size=(10000,len(set(tr))))
    null=(flip[:,id]@w.T/47).max(1)
    pv=(1+(null[:,None]>=w.mean(1)[None]-1e-12).sum(0))/10001
    dr=draw14(tr);dr/=dr.sum(1,keepdims=True)
    emb=signs(mat('meanEmbedding')[0])
    diff=.5*(values[:,:,sel]-emb[sel])
    lb=np.quantile((dr[1:]@diff.reshape(-1,47).T),.025,axis=0).reshape(410,3)
    ok=(pv<.05)&(lb.min(1)>0)
    ix=[r['case'][:-2] for r in data[::85]]
    def summary(k):
        i=ix.index(k)
        return dict(test=k,p=float(pv[i]),acc=(.5+.5*values[i][:,sel].mean(1)).tolist(),
             noOverlap=(.5+.5*values[i][:,blank].mean(1)).tolist(),gainLower=lb[i].tolist())
    return dict(ties=int(sel.sum()),families=len(set(tr)),noShared=int(blank.sum()),sig=int((pv<.05).sum()),
         passes=[ix[k] for k in np.flatnonzero(ok)],winner=summary('partDifference_cov_29'),best=summary(ix[w.mean(1).argmax()]),
         controls={k:float(.5+.5*signs(mat(k)[0])[sel].mean()) for k in ['meanEmbedding','length','tokens']})
def controls(q,log):
    ix={r.name:index14(r) for r in [MATCH,COL,UP]}
    g=grid14(q);y,_,cnt,_,f=lab14(q);colors=q['design']['colors']
    t=tied(g,f)
    raw,full,ok=baseline14(q)
    support={colors[c]:len(set(f[y==c])) for c in np.unique(y)}
    keep=[k for k,num in support.items() if num>1]
    col=read(COL/'local'/'conclusion.json')
    def macro(r):return np.mean([r['perColor'][k] for k in keep],axis=0).tolist()
    sub={k:macro(r) for k,r in col['baselines'].items()}
    sub.update({k:macro(r) for k,r in col['records'].items() if k.startswith('end_')})
    def coverage(a):
        return dict(species=int(a.sum()),stable=int(ok[a].sum()),allWhite=int((a&(y[:,None]==9)).sum()),
            correct=int(((full==y[None,:,None,None])&a[None,:,:,None]).sum()))
    ref={'many':coverage(g['multi']),'one':coverage(~g['multi'])}
    for i in np.unique(y):ref[colors[i]]=coverage(np.broadcast_to((y==i)[:,None],ok.shape))
    names=np.array([not any(c.lower() in x.lower() for c in colors) for x in g['words']]).reshape(85,4).all(1)
    clean=names&g['clean']
    a,b0=np.triu_indices(85,1);diff=y[a]!=y[b0]
    same=diff&(f[a]==f[b0]);other=diff&~same
    l=a[same];r=b0[same]
    fams=np.unique(f[l]);n=len(fams);need(n==10 and len(l)==69,'families')
    def weights(j):
        m=(f[l][None]==fams[:,None])*j
        return m[m.any(1)]/m.sum(1)[m.any(1),None]
    allw=weights(np.ones(len(l),bool));restricted=clean[l]&clean[r];wc=weights(restricted)
    lens,_=native_weights(q)
    log('ties',1,42)
    def compare(z,i,j):
        def extract(a,c):return z[:,a,:,c].transpose(1,2,0)
        return extract(i,y[i])-extract(i,y[j])+extract(j,y[j])-extract(j,y[i])
    tags=[];pairs=[];vals=[];othermean=[]
    for depth in range(41):
        quota(CTRL)
        name,part,end=field14(depth)
        def project(x):return lens(x).astype(float).mean(2)
        score=project(end[:,:,0])
        for site,z in [('name',project(name[:,:,0])),('part',project(part[:,:,0])),('end',score),
                       ('delta',score-project(end[:,:,1]))]:
            key=site+'_'+str(depth);tags.append(key)
            s=compare(z,l,r)
            need(s.shape==(3,2,69),'axis')
            vals.append(.5+.5*signs(s))
            othermean.append(float(.5+.5*signs(compare(z,a[other],b0[other])).mean()))
            for k,(i,j) in enumerate(zip(l,r)):
                pairs.append(dict(case=key+'_'+str(k),family=f[i],i=int(i),j=int(j),first=colors[y[i]],second=colors[y[j]],
                    clean=bool(restricted[k]),margins=' '.join(map(str,s[:,:,k].ravel()))))
        if depth%5==0:log('hs'+str(depth),2+depth,42)
    v=np.stack(vals);allperf=v@allw.T;cleanperf=v@wc.T
    u=allperf.mean((1,2))-.5
    flip=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    null=(flip@u.T/n).max(1)
    pv=(null[:,None]>=u.mean(1)[None]-1e-12).mean(0)
    report={};rows=[]
    for k,tag in enumerate(tags):
        s,level=tag.split('_');panel=allperf[k].mean(2);name=allperf[k-k%4].mean(2)
        good=bool(pv[k]<.05 and panel.min()>=.65)
        report[tag]=dict(panel=panel.tolist(),p=float(pv[k]),clean=cleanperf[k].mean(2).tolist(),
            families=allperf[k].mean((0,1)).tolist(),passed=good)
        rows.append(dict(layer=level,site=s,within=panel.mean(),panelMin=panel.min(),p=pv[k],clean=cleanperf[k].mean(),
             cross=othermean[k],minVsName=(panel-name).min(),passed=good))
    streak={k:[l for l in range(39) if all(report[k+'_'+str(j)]['passed'] for j in range(l,l+3))]
        for k in ['name','part','end','delta']}
    return dict(stages=ix,tied=t,source=ref,support=support,common=sub,clean=int(restricted.sum()),cleanFamilies=len(wc),
        sites=report,order=fams.tolist(),streak=streak,stableColors=[colors[y[i]] for i in np.flatnonzero(ok.all(1))]),pairs,rows
if __name__=='__main__':stage14(CTRL,controls,C14)
