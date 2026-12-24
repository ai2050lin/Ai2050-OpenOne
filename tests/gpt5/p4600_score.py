"""Family-weighted outcomes for P4600. Selector values are not tuned on this panel."""
from p4600_gpu import *
def valid(tag):
    seal60()
    dr=D/tag/'local';p=jsonread(dr.parent/'offline_plan.json');run=jsonread(dr/'index.json')
    need(p['offline']and p['phase']==4600 and p['parent']==parent and p['snapshot']==ix['snapshot'] and p['stage']==tag,'stage')
    need(p['design']['arms']==labels60 and run['state']=='completed' and run['start']>jsonread(D/'seal.json')['time'],'order')
    check(D/'seal.json',p['design']['seal']);check(dr.parent/'offline_plan.json',run['plan'])
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    for k,h in run['files'].items():check(dr/k,h)
    need(max(jsonread(dr/'checks.json').values())<.0005,'numerical')
    return dr
def stats(g,x,den,sign):
    val=g.C@x
    return dict(gain=ratio(g,x,den),positive=int((val>0).sum()),
         p=float((1+(np.abs(sign@val)>=abs(val.sum())-1.e-12).sum())/50001))
def score_group(f,Y,l,full):
    # Y[arm, target, frame, reference, color]
    g=Family(f);sign=np.random.default_rng(4600).integers(0,2,(50000,g.n),dtype=np.int8)*2-1
    z=Y-Y.mean(-1,keepdims=True)
    target=z[0];ans=target.argmax(-1)
    mean=lambda x:x.reshape(len(f),-1).mean(1)
    sq=lambda x:mean(x*x)
    loss={k:sq(u-target) for k,u in zip(labels60,z)}
    output=dict(n=len(f),families=g.n,originalCorrect=float((ans==l[:,None,None]).mean()),arms={},tests={})
    for k,u in zip(labels60,z):
        mu=u.mean(2,keepdims=True)
        drift=sq(u-mu);ens=sq(mu-target)
        need(np.allclose(ens+drift,loss[k],atol=1.e-6,rtol=1.e-6),'bias-variance')
        winners=u.argmax(-1)
        h=winners==ans
        info=dict(mse=g.avg(loss[k]),var=g.avg(drift),avgError=g.avg(ens),same=g.ci((winners==winners[:,:,:1]).all(2).mean(1)),
            match=g.ci(mean(h)),allMatch=g.ci(h.all(2).mean(1)),exact=int(h.all((1,2)).sum()),
            correct=g.ci(mean(winners==l[:,None,None])),ensembleMatch=g.ci(mean(mu.argmax(-1)==ans)))
        if k.startswith('s0') or k.startswith('s8'):
            base=loss['base'+k[1]]
            info.update(R=reg(g,loss[k],base),drift=ratio(g,drift,base),ensembleR=reg(g,ens,base))
            info['stable']=bool(info['drift'][2]<.05 and info['same'][1]>=.90 and info['R'][1]>0)
        output['arms'][k]=info
    for s in (0,8):
        pref=f's{s}m';base=loss['base'+str(s)]
        need(not full or g.avg(base)>.001,'base')
        diff={}
        for label,k in [('base','base'+str(s)),('first',pref+'0'),('rmsResidual',pref+'30'),('rmsHeads',pref+'29'),('gateProduct',pref+'15'),('gateDerivative',pref+'63')]:
            diff[label]=stats(g,loss[k]-loss[pref+'31'],base,sign)
        holm(diff)
        non=ratio(g,loss[pref+'31']-loss[pref+'19'],base)
        inter=ratio(g,loss[pref+'30']+loss[pref+'29']-loss[pref+'28']-loss[pref+'31'],base)
        output['tests'][str(s)]=dict(arms=diff,simpleMinusFull=non,noninferior=bool(non[1]>-.05 and output['arms'][pref+'19']['R'][1]>0),rmsInteraction=inter)
    return output
def field60(dr,rows):
    g=Family(np.array([v['target']['family']for v in rows]))
    tr=np.load(dr/'trace.npz')
    out={}
    for s,k in branches:
        track=[]
        for l in range(s,14):
            e=tr[f'{s}_{k}_{l}'].astype(float).reshape(len(rows),6,2,6).mean(1)
            z={}
            for j,label in enumerate(['name','question']):
                de,ce,ae,re,base,original=e[:,j].T
                z[label]=dict(d=reg(g,de,base),center=ratio(g,ce,base),target=reg(g,ae,base),
                              drift=ratio(g,re,base),D=g.avg(original),mse=g.avg(ae),base=g.avg(base))
            track.append(z)
        out[f's{s}m{k}']=track
    return out
def readscores(dr,rows):
    R=np.load(dr/'outputs.npz')
    need(R['arms'].tolist()==labels60,'labels')
    Y=R['y40'].astype(float).reshape(len(labels60),len(rows),2,3,11)
    need(np.isfinite(Y).all() and abs(Y[0]-Y[0,:,:,:1,:]).max()<.0005,'outcome')
    return Y
def report(tag):
    dr=valid(tag)
    rows=jsonread(D/'panel.json')['panel'];Y=readscores(dr,rows)
    g=np.array([u['target']['family']for u in rows]);l=np.array([u['gold']for u in rows])
    gold=(Y[0].argmax(-1)==l[:,None,None]).all((1,2))
    a=np.ones(len(rows),bool)
    masks=dict(all=a,unseen=np.array([not u['old']for u in rows]),both=gold,form0=np.array([u['target']['form']==0 for u in rows]))
    masks['form1']=~masks['form0']
    out={}
    for key,select in masks.items():
        if len(set(g[select]))>=2:out[key]=score_group(g[select],Y[:,select],l[select],key=='all')
    for j in [0,1]:out['frame'+str(j)]=score_group(g,Y[:,:,j:j+1],l,False)
    out['correctCount']=int(gold.sum())
    save(D/'scores.json',out);save(D/'field.json',field60(dr,rows))
    print('correct',out['correctCount'])
    for k,info in out['all']['arms'].items():
        print(k,*[round(info[m][0],4)for m in ['R','drift','same','allMatch']if m in info],round(info['mse'],5),info.get('stable'))
    for s,test in out['all']['tests'].items():
        print(s,[(k,round(v['gain'][0],4),v['pass'])for k,v in test['arms'].items()])
if __name__=='__main__':report(sys.argv[-1])
