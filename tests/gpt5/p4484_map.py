"""P4484: development fold selection on 47 disjoint genera, transfer to 85 other genera."""
import p4482_lock as prev
from p4482_lock import (src0,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
BASE=LAST.parent/'p4484'
REF='4325e87f38484c7c0ae39415b0aa19e3015a2a1a6f39fdff69c7d924120035ae'
def init(entry,tag,title,hyp,method,rule,q,s,extra=(),cuda=False,layers=range(41),boundary='Name end, part end, joint marker, answer'):
    plan,q,s=plan_for(entry,tag,'P4484 '+title,hyp,method,rule,q,
        dict(previous=REF,seed=4440,**s),['p4481_source.py','p4482_lock.py']+list(extra),cuda,layers,boundary)
    key='p4484-'+tag
    plan['dataset'].update(id=key,exposure='P4478 exposed species. Training on 47 genera with different color references, no family overlap with 85 same-color evaluation genera. New conditions only when stated.')
    plan['analysis']['method_version']=key+'-v1'
    plan.update(objective='区分物名本身、提前提示颜色及部位条件对后续读取的作用。',alternatives='同词片、名称类型、长度、属先验、格式、后段重读、普遍扰动。')
    validate_plan(plan);return plan,q,s
def origin():
    need(file_sha(LAST/'complete.json')==REF,'P4482')
    prev.source(sent,['questions.json'])
    prev.source(fresh,['questions.json','main_gate.json','embeddings.npz','main_address.npz','main_base.npz','main_28.npz','main_30.npz'])
    need(read(fresh.D/'main_gate.json')['passed'],'natural')
def groups():
    a=dataset(fresh)['cases']
    i,j=prev.indices(dataset(sent));test=set(prev.fam(dataset(sent)))
    use=np.array([a[k]['family'] not in test for k in i[:,0,0,0]])
    need(use.sum()==47,'disjoint')
    ix=np.concatenate([i[use],j])
    meta=[a[k] for k in ix[:,0,0,0]];f=np.array([v['family'] for v in meta])
    return ix,f,meta
def layout():
    ix,f,_=groups()
    v=ix.reshape(len(f),2,2,2,2).transpose(4,0,2,3,1)
    return v,f
def source():
    q=dataset(fresh);return dict(q,cases=q['cases'][:2720])
def baseline(rows):
    a=np.load(fresh.D/'embeddings.npz')
    lut=dict(zip(a['keys'],f64(a['vectors'])))
    def tokens(x):return [x['ids'][i] for i in x['spans']['N']]
    emb=np.stack([np.mean([lut[t] for t in tokens(v)],axis=0) for v in rows])
    grams=[]
    for v in rows:
        x=' '+v['noun'].lower()+' '
        grams.append(set(x[i:i+3] for i in range(len(x)-2)))
    vocab=sorted(set.union(*grams))
    char=np.array([[k in z for k in vocab] for z in grams],float)
    return dict(mean=emb,char=char,last=np.stack([lut[tokens(v)[-1]] for v in rows]))
def diff(x):
    return (x[:,0]-x[:,1]).reshape(len(x)*2,-1)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def ridge(X,T,y):
    gram=X@X.T
    return (T@X.T)@np.linalg.solve(gram+np.eye(len(X))*.25,y)
def grouped(v):
    return v.reshape(len(v)//2,-1)
def R(y,p):
    return float(1-np.square(y-p).sum()/max(1e-12,np.square(y).sum()))
def pair(x):
    # x: pair, species, name, hidden
    d=x[:,0]-x[:,1];m=(unit(d[:,0])*unit(d[:,1])).sum(1)
    return (np.sign(m)+1)*.5
def twins(x):
    return x.reshape(len(x)//2,2,-1)[:,::-1].reshape(x.shape)
def trial(y,v,fo):
    return flow.prev.test_forecast(grouped(y),grouped(v),np.zeros_like(grouped(y)),fo)
def fold(f):
    return np.array([int(digest(['p4484',x])[:8],16)%5 for x in f.tolist()]).repeat(2)
def oof(x,y,fo):
    z=np.empty_like(y)
    for j in np.unique(fo):
        left=fo!=j;z[~left]=ridge(x[left],x[~left],y[left])
    return z
def targets():
    q=np.load(fresh.D/'main_address.npz')
    V,F=layout();v=V[0]
    d={'color':center(np.load(fresh.D/'main_base.npz')['scores']),
       **{k:f64(q[k])[:,None] for k in ['gate','up','z']},
       **{str(l):f64(np.load(fresh.D/f'main_{l}.npz')['head'][:,:128]) for l in HEAD}}
    return {k:np.stack([diff(x[v[...,j]]) for j in range(2)],1) for k,x in d.items()}
def views(x):
    return dict(flower=x[:,0],fruit=x[:,1],joint=x.reshape(len(x),-1),interaction=x[:,0]-x[:,1])
def input0(l,v):
    h=np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')
    return f64(h[v[0,...,0],0])

ROOT=BASE/'map';D=ROOT/'local';PF=ROOT/'preflight.json'
RULE=('P4478 NP and PN 2720 main legacy grid. NP name prefix identical across parts, PN part prefix identical across names. '
 'No other-family name label for test. Select on 47 discovery different-reference genera only; 85 same-color genera '
 'from different families for transfer; 38 overlapping diff omitted. Five hash folds grouped by family. '
 'For each hs0..40 at NP final name use paired species difference divided by its L2 norm, predict two parts of '
 '11 centered first color masses separately via ridge .25 no intercept, same or opposite name. Compare lexical '
 'last and mean embedding and char trigram. Earliest center of three consecutive boundaries within .02 of best '
 'three-mean training out-of-fold joint R, no fixed layer limit. Largest three-block increase ending no later '
 'than selected boundary (at least 3) as candidate intervention window. Report four positions, both orders '
 'using the same NP flower/fruit targets in discovery; only pre-answer NP noun selected. Secondary forecast g,u,z '
 'and B28/30 heads only where selected depth before them. Main held R>.1 and gain>=.05 lower>0 vs each baseline '
 'incl zero. Family bootstrap conditional fit 4000 seed4475. Previously exposed cases. Technical check causal '
 'prefix equality for NP name slots and PN part slots. CPU 1800s, 3 threads, <12MiB disk.')
def design():
    return init(__file__,'map','物名位置的分段预报与交叉名称检验','在部位出现前，物名末位已经有可预报同属颜色差的可迁移表示。',
        '仅异科开发选择，跨科比较词形、词嵌入、所有自然边界并冻结较早候选段。',RULE,source(),
        dict(hashes=prev.IDX,criterion='three_mean',foldseed=4484))
def prior():
    origin()
    prev.source(fresh,[f'main_hs{l:02d}.npy' for l in range(41)])
def prediction(x,y,fo):
    X=unit(diff(x));out=oof(X[:94],y[:94].reshape(94,-1),fo)
    return out.reshape(y[:94].shape)
def window(vals):
    means=np.convolve(vals,np.ones(3)/3,'valid')
    l=int(np.flatnonzero(means>=means.max()-.02)[0]+1)
    h=max(3,l);a=int(np.argmax(vals[3:h+1]-vals[:h-2]))
    return l,a
def invariance(rows,v):
    prefix=lambda u,k:u['ids'][:u['pos'][k]+1]
    for i,j in zip(v[0,...,0].flatten(),v[0,...,1].flatten()):
        need(prefix(rows[i],0)==prefix(rows[j],0),'NP prefix')
    for part in [0,1]:
        names=v[1,...,part].flatten()
        need(len({tuple(prefix(rows[i],1)) for i in names})==1,'PN prefix')
def record(q,layer):
    v,f=layout();h=np.load(fresh.D/f'main_hs{layer:02d}.npy',mmap_mode='r')
    need(np.array_equal(h[v[0,...,0],0],h[v[0,...,1],0]),'NP causal '+str(layer))
    for j in [0,1]:
        x=h[v[1,...,j].flatten(),1]
        need(np.all(x==x[0]),'PN causal '+str(layer))
    return h
def arranged(q,dep):
    v,_=layout();x=input0(dep,v);a=np.array(q['cases'],object)[v[0,...,0].flatten()]
    B=baseline(a);return dict(selected=x,**{k:z.reshape(132,2,2,-1) for k,z in B.items()})
def evaluate(q,dep):
    Y=targets();inputs=arranged(q,dep);out={}
    for key,tg in Y.items():
        if dep>dict(gate=34,up=34,z=34,**{'28':28,'30':30}).get(key,40):continue
        for k,X in inputs.items():
            x=unit(diff(X));z=ridge(x[:94],x[94:],tg[:94].reshape(94,-1)).reshape(tg[94:].shape)
            out[key+'_'+k]=z
        out[key+'_target']=tg[94:]
    return out
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1800);log('open',0,42);save(D/'questions.json',q)
    v,f=layout();invariance(q['cases'],v);fo=fold(f[:47]);y=targets()['color']
    stats=[];curves=[];pairing=[]
    for l in range(41):
        h=record(q,l);row=[];ps=[]
        for order in [0,1]:
            for pos in range(4):
                x=f64(h[v[order,:47,:,:,0],pos])
                z=prediction(x,y,fo)
                row.append([R(u,views(z)[k]) for k,u in views(y[:94]).items()])
                ps.append(float(pair(x).mean()))
        curves.append(row);pairing.append(ps)
        if l%4==0:log('boundary'+str(l),l+1,42)
    curves=np.array(curves);dep,start=window(curves[:,0,2])
    np.savez(D/'map.npz',curves=curves,assignment=pairing,depth=dep,start=start)
    np.savez(D/'predictions.npz',**evaluate(q,dep))
    log('selected_hs'+str(dep)+'_B'+str(start),42,42)
def assess(Y,fo):
    report={}
    for key in sorted([k[:-7] for k in Y if k.endswith('_target')]):
        grp={};report[key]=grp
        for tag,z in views(Y[key+'_target']).items():
            y=grouped(z);pick=views(Y[key+'_selected'])[tag];a=grouped(pick)
            refs={k:grouped(views(Y[key+'_'+k])[tag]) for k in ['mean','char','last']}
            refs['zero']=np.zeros_like(y)
            tests={k:flow.prev.test_forecast(y,a,g,fo) for k,g in refs.items()}
            grp[tag]=dict(R=tests['zero']['R'],controls=tests,opposite=trial(z,twins(pick),fo),
                     passed=all(t['passed'] for t in tests.values()))
    return report
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    m=np.load(D/'map.npz');c=m['curves'];dep,start=window(c[:,0,2]);v,f=layout()
    need(q==read(D/'questions.json') and dep==m['depth'] and start==m['start'],'lock')
    h=record(q,dep);tg=targets()['color']
    z=prediction(input0(dep,v),tg,fold(f[:47]))
    need(abs(R(tg[:94],z)-c[dep,0,2])<1e-11,'oof')
    Y=dict(np.load(D/'predictions.npz'))
    need(all(np.allclose(Y[k],u,rtol=0,atol=1e-11) for k,u in evaluate(q,dep).items()),'predictions')
    stats=[];tab=[]
    for l in range(41):
        for a in range(8):
            stats.append(dict(layer=l,order=['NP','PN'][a//4],pos=['name','part','joint','answer'][a%4],
                flower=float(c[l,a,0]),fruit=float(c[l,a,1]),joint=float(c[l,a,2]),interaction=float(c[l,a,3]),
                match=float(m['assignment'][l,a]),selected=bool(l==dep and a==0)))
    inputs=arranged(q,dep)
    for i,key in enumerate(f[47:]):
        tab.append(dict(family=str(key),pair=i,taxon=q['cases'][int(v[0,i+47,0,0,0])]['taxon'],
            match=float(pair(inputs['selected'][47:])[i]),mean=float(pair(inputs['mean'][47:])[i]),
            error=float(np.square(Y['color_selected'][i*2:i*2+2]-Y['color_target'][i*2:i*2+2]).sum())))
    out=assess(Y,f[47:])
    return dict(depth=dep,start=start,cv=float(c[dep,0,2]),devfamilies=len(set(f[:47])),testfamilies=len(set(f[47:])),
        matching={k:ci(pair(x[47:]),f[47:]) for k,x in inputs.items()},forecast=out),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
