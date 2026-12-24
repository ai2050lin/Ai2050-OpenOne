"""Frozen endpoints and structured diagnostics, family is the unit of inference."""
from p4603_forecast import *
import csv
def logmargin(z,new):
    u=z.copy()
    ix=np.arange(len(new))
    y=u[ix,:,:,new]
    u[ix,:,:,new]=-np.inf
    return y-np.logaddexp.reduce(u,axis=-1)
def shift(a,base,new,gold):
    ix=np.arange(len(new))
    return a[ix,:,:,new]-a[ix,:,:,gold]-base[ix,:,:,new]+base[ix,:,:,gold]
def perf(f,pr,actual):
    ref=J(pr['gradient']);truth=J(actual);out={};err={}
    for k,x in pr.items():
        e=J(x)
        err[k]=(e[0]-truth[0])**2
        out[k]=[dict(mse=f.avg((y-t0)**2),sign=f.avg(.5+.5*np.sign(y*t0)),linearMSE=f.avg((y-g0)**2),
                    rawRMSE=float(np.sqrt(f.avg((b-h)**2)))) for y,t0,g0,b,h in zip(e,truth,ref,x,actual)]
    out['primary']=holm({k:f.test(err[k]-err['hs8'])for k in ['zero','role','form','emb','hs8_direct']})
    return out
def paired(f,v,j):
    return holm({k:f.test(v[j]-v[i])for i,k in enumerate((['base']if len(v)==4 else [])+methods)if i!=j})
def transfer(f,delta,probe):
    out={}
    for name,v in [('F',delta),('probe',probe)]:
        z=J(v);names=(['base']if len(v)==4 else [])+methods
        out[name]={k:dict(mean=f.test(z[j]),both=f.avg((z[j]>0).all(-1)),byRole=[f.avg(v[j,...,l])for l in range(4)],
                gap2=f.avg(v[j,...,0]-v[j,...,1]),gap3=f.avg(v[j,...,2]-v[j,...,3]),wrongAbs=f.avg(abs(v[j][:,:,[1,3]])))
                for j,k in enumerate(names)}
        out[name]['primary']=paired(f,z,names.index('right'))
    return out
def measure(f,score,base,Y,Z,delta):
    # P4602 roles and strict criteria, with only the labels remapped.
    t0=strong(f,base,np.concatenate([score]*3),Y,Z,np.concatenate([delta]*3))
    out={'eligible':t0['eligible']}
    for j,k in enumerate(methods):
        suffix=['Raw','One','Multi'][j]
        out[k]=t0['strong'+suffix];out['uniform_'+k]=t0['uniform'+suffix]
    I=np.arange(len(Y))
    for k,a in zip(methods+['previous'],list(score)+[rel(np.load(R/'reload1/local/scores.npy')[8])]):
        orig=base.argmax(-1)
        top=a.argmax(-1)
        hits=top==Z[:,None,None];safe=top==orig
        others=(top!=Y[:,None,None])&~hits
        wins=a[I,:,:,Z]>a[I,:,:,Y]
        out[k+'_competition']=dict(teaching=f.avg(hits[:,:,0]),third=f.avg(others[:,:,0]),
            thirdAfterWinning=int((wins&others)[f.on,:,0].sum()),beatsOld=int(wins[f.on,:,0].sum()),
            trainHits=int(hits[f.on,:,0].sum()),strict=int((hits[:,:,target].all(-1)&safe[:,:,protected].all(-1))[f.on].sum()),
            hold=f.avg(safe[:,:,protected].all(-1)),latin3=f.avg(hits[:,:,[0,1,12]].all(-1)),
            teachMargin=f.avg((logmargin(a,Z)-logmargin(base,Z))[:,:,0]),
            hitAliasRewrite=f.avg(hits[:,:,4]),hitAliasExtra=f.avg(hits[:,:,13]),
            harmAlias=f.avg(~safe[:,:,[9,10,15]]),harmLeaf=f.avg(~safe[:,:,[2,5,8,11]]))
    return out
def score63(tag):
    doc=material62();pairs=doc['pairs']
    d=valid63(tag);p=jsonread(d.parent/'offline_plan.json');check(E/'seal.json',p['design']['sealed'])
    dr=sealed63(p['design']['source'])
    v=np.load(d/'output.npz');base=rel(np.load(G/'base.npy').reshape(-1,1,16,11).repeat(2,axis=1)).astype(float)
    score=np.stack([rel(z)for z in v['main'].transpose(1,0,2,3,4)]).astype(float)
    Y,Z=[np.array([p[k]for p in pairs])for k in ['gold','new']]
    delta=np.stack([shift(a,base,Z,Y) for a in score])
    df=np.stack([logmargin(a,Z)-logmargin(base,Z)for a in score])
    actual=df[...,receivers]
    prob=v['probe'].transpose(1,0,2,3,4).astype(float)
    prob[:,:,1]=prob[:,:,1][:,:,[1,0,3,2]]
    prev=np.concatenate([base[None],score])[...,receivers,:]
    probe=(prob[...,7]-prob[...,5])-(prev[...,7]-prev[...,5])
    pr=dict(np.load(E/'pred.npz'));err=dict(np.load(E/'err.npz'))
    q=np.load(E/'plan.npz')
    stats={}
    for g in [85,98]:
        f=Families(pairs,g)
        metrics={k:[float(np.sqrt(f.avg(x[:,:]**2)/f.avg(y[:,:]**2)))for x,y in zip(a[:2],a[2:])]for k,a in err.items()}
        stats[str(g)]=dict(coverage=int(f.on.sum()),competition=measure(f,score,base,Y,Z,delta),transfer=transfer(f,actual,probe),
            forecast=perf(f,pr,actual),relativeErrorAD=metrics,
            predictedTeach=[f.avg(a[:,:,0])for a in q['oracle']])
    save(E/'report.json',stats)
    np.savez(E/'values.npz',F=df,probe=probe,delta=delta,top=score.argmax(-1))
    with (E/'pairs.csv').open('w',newline='',encoding='utf8')as fh:
        w=csv.writer(fh)
        w.writerow(['source','family','pair','teacher','neighbor','condition','teachHit','sixHit','tenSafe','damage','Fgap','estHs8','local','probeGap','probeGapBefore'])
        for i,pair in enumerate(pairs):
            for j in range(2):
                for a,k in enumerate(methods):
                    top=score[a,i,j].argmax(-1);hit=top==Z[i];safe=top==base[i,j].argmax(-1)
                    w.writerow([pair['group'],pair['family'],i,*[e['id']for e in pair['ab'][::1-2*j]],k,int(hit[0]),int(hit[target].all()),int(safe[protected].all()),
                        int((~safe[protected]).sum()),J(actual[a,i,j]),J(pr['hs8'][a,i,j]),J(pr['gradient'][a,i,j]),J(probe[a+1,i,j]),J(probe[0,i,j])])
    print('scored',sha(E/'report.json'))
if __name__=='__main__':score63(sys.argv[-1])
