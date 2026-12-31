"""Within-scene native contrasts. Reversible natural alignment is not a causal path claim."""
import p4777_stats as d
from p4777_stats import *
def table(path,items):
    with (release/path).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def cos(x,y):
    return float((x*y).sum()/max(1e-15,((x*x).sum()*(y*y).sum())**.5))
def rms(x):return float(np.sqrt(np.mean((x*x).sum(-1))))
def contrasts(x):
    # dims pair, mapping, order, cue type, selected position, units
    v=x.reshape(64,3,2,2,2,-1).astype('float64')
    z=(v[:,:,:,:,0]-v[:,:,:,:,1]);z[:,:,1]*=-1
    t=(z[:,0]+z[:,1])/2;c=(z[:,0]-z[:,1])/2;natural=z[:,2]
    assert np.allclose(t+c,z[:,0]) and np.allclose(t-c,z[:,1])
    return t,c,natural
def metrics(name,x):
    t,c,n=contrasts(x);out=[]
    for h,key in enumerate(names2):
        u,v,w=[a[:,:,h] for a in (t,c,n)]
        # Average after topic alignment across opposite quote placements. This cancels
        # a pure cue/position main effect. It need not cancel content-by-cue interactions.
        uf,vf,wf=[z.mean(1)for z in (u,v,w)]
        total=max(1e-15,rms(u)**2+rms(v)**2)
        out.append(dict(node=name,form=key,topicRMS=rms(u),codeRMS=rms(v),directRMS=rms(w),
         orderEvenTopic=rms(uf)**2/total,orderEvenCode=rms(vf)**2/total,
         orderEvenShare=rms(uf)**2/max(1e-15,rms(uf)**2+rms(vf)**2),
         orderEvenDirect=cos(uf,wf),orderEvenCross=cos(uf,t[:,:,1-h].mean(1)),
         share=rms(u)**2/max(1e-15,rms(u)**2+rms(v)**2),
         topicToDirect=cos(u,w),codeToDirect=cos(v,w),topicCross=cos(u,t[:,:,1-h]),codeCross=cos(v,c[:,:,1-h]),
         topicSwap=cos(u[:,0],u[:,1]),codeSwap=cos(v[:,0],v[:,1])))
    return out
def atlas():
    d.load_data();check_write(R,1<<30)
    release.mkdir(exist_ok=True)
    F=read(prev/'main/lock.json')
    series=[];native=[];heads=[];later=[]
    for l in [8,14,15,16,17,18,19,20,21,24,28,31]:
        key=f'hs{l}';series.extend(metrics(key,join(key)))
    for l in range(14,21):
        heads.extend(metrics(f'B{l}/H{F[str(l)]["H"][0][0]}',join(f'{l}Hwrite')))
        heads.extend(metrics(f'B{l}/M8',join(f'{l}Mwrite')))
        for k in ['G','U','M']:
            raw=join(f'{l}{k}')
            for h,unit in enumerate(F[str(l)]['M'][0]):
                native.extend(metrics(f'B{l}/U{unit}/{k}',raw[:,h:h+1]))
    for key in ['edge21','edge28','gate','up','z']:
        x=join(key,1)
        features=[(key,x)]if key.startswith('edge')else[(f'B31/U{uid}/{key}',x[:,:,h:h+1])for h,uid in enumerate(anchor)]
        for node,y in features:
            series.extend(metrics(node,y[0]))
            for h,form in enumerate(names2):
                i=a[(mode==h)&(mapping<2)]
                wrong=y[0,i^1]-y[0,i]
                for k,arm in enumerate(arms):
                    shift=y[k,i]-y[0,i]
                    later.append(dict(node=node,form=form,arm=arm,rms=rms(shift),
                     oppositeProjection=float((shift*wrong).sum()/max(1e-16,(wrong*wrong).sum())),oppositeCos=cos(shift,wrong)))
    for path,v in [('states.csv',series),('writers.csv',heads),('units.csv',native),('downstream.csv',later)]:table(path,v)
    par=base/'p4776/llama.json'
    write(release/'llama.json',dict(run=run,parent=dict(path='../p4776/llama.json',sha=sha(par)),weights=read(R/'verified.json'),
      evidence={k:sha(R/k)for k in ['main3/done.json','seal.json','main2_seal.json','main3_seal.json','protocol.md','case_results.jsonl','conclusion.json']},
      position='last prompt colon, 0-based blocks & units, first continuation only',layers={str(l):F[str(l)]for l in range(14,21)},
      downstream=anchor,branches=read(M/'arms.json'),scope='B15-18 primary; B14-20 comparison; no individual necessity claim'))
if __name__=='__main__':atlas()
