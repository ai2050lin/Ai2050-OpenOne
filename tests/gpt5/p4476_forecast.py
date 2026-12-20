"""P4476 forecasts from P4475 only. Never open P4476 interventions during fitting."""
import p4476_natural as nat, p4475_causal as prev, p4475_forecast as oldf
from p4476_natural import (p,BASE,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,make,re)
from p4475_forecast import ci
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
PREV=read(p.BASE/'verification.json')['stages']
RULE=('Development. Freeze before interventions. Responses of all aligned new main dyads including failures; '
 'never use true labels to fit or route predictions. Train P4475 only, excluding test family, genus and Latin '
 'epithet prefixes (first 5 characters) on either side. Use opposite order. Natural paired 11 centered logits '
 'and z9998 differences predicted by P4475 linear ridge normalized per branch, lambda .25. Compare embedding, '
 'hs28/32, heads A+B, adjacent, units C+D. Separate same name vs OTHER name & reversed order and raw other '
 'output difference. No adaptation to test. Separately fit P4475 390 historical intervention rows incl controls '
 'to predict changes under H, HZ, H-HZ, Z from same input A+B or z and other-name input. No test intervention '
 'value. Baseline other-order P4475 natural gap scaled by old OLS for H, and zero. Rank pre-H risk by raw '
 '11-way lead and predicted lead. Primary pooled diff panel: R >.10, >=.05 over comparison (adjacent natural, '
 'scaled for H), 95% dyad lower on error improvement positive, both names reported, >=30 genera. '
 'Cross-name prediction requires R>.10 upper bound on relative mean loss <1. Organ and same secondary, no '
 'claim of true colors. Seed4475 4000 genus resamples; CPU 1200s disk1GiB.')
def data():
    q=read(nat.D/'questions.json')
    return dict(q,cases=[r for r in q['cases'] if r['stage']=='main'])
def design():
    q=data()
    return make(__file__,'forecast','P4476 旧数据预报新属双名颜色分差与交换后的头和 9998 响应',
        '物种差在别名和顺序变化后仍可被原生分支预报。','只在 P4475 拟合，剔除同科同属同词根后预测新批。',RULE,q,
        dict(source=file_sha(nat.D/'index.json'),parent=prev.REF,old=PREV['causal']['index'],seed=4475),
        ['p4476_natural.py'],False,list(range(41)),'Before interventions. Full dyads, selected activations only.')
def prior():
    b.prior(nat)
    need(read(nat.D/'conclusion.json')['main']['passed'],'main format')
    for mod in [prev,oldf.nat]:
        ix=read(mod.D/'index.json')
        need(file_sha(mod.D/'index.json')==PREV[mod.ROOT.name]['index'] and src.inventory(mod.D)==ix['files'],'old source')
def center(x):
    z=x[...,:11].astype(float);return z-z.mean(-1,keepdims=True)
def diff(x):
    return x[1::2]-x[::2]
def native(mod,rows):
    path=mod.D
    emb=np.load(path/'embeddings.npz')
    lookup=dict(zip(emb['keys'],floats(emb['vectors'])))
    v=dict(emb=np.stack([np.mean([lookup[r['ids'][i]] for i in r['spans']['N']],0) for r in rows]))
    for l in [28,32]:v['hs'+str(l)]=floats(np.load(path/f'main_hs{l:02d}.npy',mmap_mode='r')[:,3])
    for key,l in [('a',28),('b',30)]:
        u=floats(np.load(path/f'main_{l}.npz')['head'])
        v[key]=u[:,:128];v[key+'2']=u[:,128:]
    for key,l in [('c',30),('d',31)]:v[key]=floats(np.load(path/f'main_{l}.npz')['z'][:,:1])
    v['z']=floats(np.load(path/'main_B34.npz')['product'][:,9998:9999])
    v['x']=center(np.load(path/'main_base.npz')['scores'])
    return {k:diff(x.astype(float)) for k,x in v.items()}
def trainarms():
    d=prev.D;rows=read(d/'questions.json')['cases']
    v={key:diff(floats(np.load(d/f'block{l}.npz')['heads'][:,0]).astype(float)) for key,l in [('a',28),('b',30)]}
    v['z']=diff(floats(np.load(d/'block34.npz')['z'][:,:1]).astype(float))
    x=center(np.load(d/'scores.npy'))
    v['x']=diff(x[:,0])
    for k in ['H','HZ','Z']:
        dx=x[:,prev.ARMS.index(k)]-x[:,0]
        v[k]=-.5*diff(dx)
    v['cut']=v['H']-v['HZ']
    return rows,v
def split(old,rows):
    def meta(two):
        return {r['family'].lower() for r in two},{r['genus'].lower() for r in two},{r['taxon'].lower().split()[-1][:5] for r in two}
    pool=[meta(old[i:i+2]) for i in range(0,len(old),2)]
    selections=[]
    for j in range(0,len(rows),8):
        ban=meta(rows[j:j+2])
        keep=[a for a,x in enumerate(pool) if all(s.isdisjoint(t) for s,t in zip(x,ban))]
        for o in ['PN','NP']:selections.append([a for a in keep if old[2*a]['order']==o])
    return selections
def fit(v,new,rows,sel,methods,log,label):
    pairs=len(rows)//2;count=pairs//4
    keys=set('x')
    for feat,_ in methods.values():
        if feat!="scale":keys.update(feat)
    data={k:(v[k]@v[k].T,new[k]@v[k].T) for k in keys}
    out={}
    for k,(comp,target) in methods.items():out[k]=np.zeros((pairs,v[target].shape[-1]))
    for t,idx in enumerate(sel):
        if t%80==0:log(label,t,len(sel))
        j=t//2*4+t%2;where=[j,j+2]
        ids=np.array(idx);need(len(ids)>=24,'coverage')
        b0={}
        for key,(a,b1) in data.items():
            norm=max(1e-12,np.mean(a[ids,ids]))
            b0[key]=(a[np.ix_(ids,ids)]/norm,b1[np.ix_(where,ids)]/norm)
        cache={}
        for k,(comp,target) in methods.items():
            if comp=='scale':
                x=v['x'][ids];y=v[target][ids]
                out[k][where]=new['x'][where]*(x*y).sum()/max(1e-10,(x*x).sum())
            else:
                if comp not in cache:
                    K,B=map(lambda a:sum(a)/len(comp),zip(*(b0[key] for key in comp)))
                    cache[comp]=np.linalg.solve(K+.25*np.eye(len(ids)),B.T).T
                out[k][where]=cache[comp]@v[target][ids]
    log(label,len(sel),len(sel))
    return out
def risk(pred):
    x=center(np.load(nat.D/'main_base.npz')['scores']);i=np.arange(len(x));w=x.argmax(1)
    def gap(v):
        y=v.copy();y[i,w]=-np.inf
        return v[i,w]-y.max(1)
    def delta(v):return np.repeat(v,2,axis=0)*np.where(i%2==0,1.,-1.)[:,None]
    return dict(base=gap(x),heads=gap(x+delta(pred['H'])),simple=gap(x+delta(pred['simple'])))
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('start',0,4)
    rows=q['cases'];base=oldf.data()['cases']
    nat0=native(oldf.nat,base);new=native(nat,rows)
    nr=split(base,rows);methods={}
    for name,comp in [('heads',('a','b')),('adj',('a2','b2')),('units',('c','d')),('emb',('emb',)),('hs28',('hs28',)),('hs32',('hs32',))]:
        for goal in ['x','z']:methods[name+'_'+goal]=(comp,goal)
    log('features',1,4)
    y=fit(nat0,new,rows,nr,methods,log,'natural')
    data0,arms=trainarms();ar=split(data0,rows)
    sa={t:(('a','b'),t) for t in ['H','HZ','cut']}
    sa.update(Z=(('z',),'Z'),simple=('scale','H'))
    pred=fit(arms,new,rows,ar,sa,log,'causal')
    save(D/'questions.json',q);save(D/'folds.json',dict(natural=nr,causal=ar))
    np.savez(D/'before.npz',**pred);np.savez(D/'danger.npz',**risk(pred))
    np.savez(D/'natural.npz',**y,x=new['x'],z=new['z'])
    log('done',4,4)
def loss(y,pred,compare=None):
    # Each unit is a genus, both names and orders remain together.
    def energy(x):return (x**2).reshape(len(x),-1).sum(1)
    target=energy(y);err=energy(y-pred);den=max(target.sum(),1e-12)
    ix=np.random.default_rng(4475).integers(len(y),size=(4000,len(y)))
    def report(v):
        return [float(v.sum()/den),*np.quantile(v[ix].sum(1)/np.maximum(target[ix].sum(1),1e-12),[.025,.975]).tolist()]
    out=dict(R=report(target-err))
    if compare is not None:out['gain']=report(energy(y-compare)-err)
    return out
def masks(rows):
    samples=rows[::8]
    a={tag:np.array([v['panel']==tag for v in samples]) for tag in ['diff','same','organ']}
    a['no_shared_diff']=a['diff']&np.array([not v['shared'] for v in samples])
    return a
def score(q,s,first):
    rows=q['cases'];v=dict(np.load(D/'natural.npz'));pred=dict(np.load(D/'before.npz'))
    need(all(np.isfinite(x).all() for x in [*v.values(),*pred.values()]),'finite')
    risk0=np.load(D/'danger.npz')
    for key,x in risk(pred).items():need(np.array_equal(risk0[key],x),'risk')
    rep={};stats=[];tab=[]
    fold=read(D/'folds.json')
    rep['training']={k:[min(map(len,x)),max(map(len,x))] for k,x in fold.items()}
    for j,x in enumerate(rows[::2]):
        tab.append(dict(case_id=x['case_id'],pair=x['pair'],panel=x['panel'],name=x['name'],order=x['order'],
            H=pred['H'][j].tolist(),Z=pred['Z'][j].tolist(),adjust=pred['cut'][j].tolist(),hue=v['heads_x'][j].tolist()))
    def shape(x):return x.reshape(-1,4,x.shape[-1])
    for group,mask in masks(rows).items():
        z=rep[group]={}
        if not mask.any():continue
        for tag in ['x','z']:
            y=shape(v[tag])[mask]
            for k,w in v.items():
                if not k.endswith('_'+tag):continue
                u=shape(w)[mask];ctrl=shape(v['adj_'+tag])[mask]
                for kind,ind in [('self',[0,1,2,3]),('alias',[3,2,1,0])]:
                    res=loss(y,u[:,ind],ctrl[:,ind])
                    z[k+'_'+kind]=res
                    stats.append(dict(group=group,method=k,source=kind,n=len(y),r=res['R'][0],low=res['R'][1],high=res['R'][2]))
            z['raw_'+tag]=loss(y,y[:,::-1])
            for j,key in [(0,'latin'),(2,'common')]:
                z[key+'_'+tag]=loss(y[:,j:j+2],shape(v['heads_'+tag])[mask][:,j:j+2])
        s0=z['heads_x_self'];z['passed']=bool(len(y)>=30 and s0['R'][0]>.1 and s0['gain'][0]>=.05 and s0['gain'][1]>0)
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
