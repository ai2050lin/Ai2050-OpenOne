"""Candidates from D objects, first two expressions only."""
from p4804_panel import *
from safetensors import safe_open
from scipy.special import expit
def getW(k):
    root=MODELS['glm'];idx=read(root/'model.safetensors.index.json')['weight_map']
    with safe_open(root/idx[k],framework='pt',device='cpu')as f:return f.get_tensor(k).float().numpy()
def hit(x,row):
    txt=x['text'].lower()
    if x['stop']=='limit' or re.search(r'\b(no|not|or|except|never|without|cannot|varies|depends)\b',txt):return False
    terms=row['accept'].split(',')
    if row['kind']=='color':
        ct=set(re.findall(r'\b(?:red|orange|yellow|black|gray|grey|brown|white|purple|pink|green|blue|gold|silver|clear|transparent)\b',txt.replace('grey','gray').replace('transparent','clear')))
        return bool(ct)and ct.issubset(terms)
    return any(re.search(r'\b'+w+(r'(?:s|es|ies)?\b'if row['kind']=='category'and w not in ('clean','transport')else '[a-z]*'),txt)for w in terms)
def centered(x):
    a=x.reshape(-1,2,3,*x.shape[1:]);return a-a.mean(2,keepdims=True)
def top(d):
    ix=[r['seq']for r in d['rows']if r['split']=='D'and r['form']<2]
    bank=np.load(R/'base/trace.npz')
    info={};total=0.;hs=[]
    for l in range(20,26):
        w=getW(f'model.layers.{l}.self_attn.o_proj.weight').T.reshape(32,128,-1)
        nm=bank['name'+str(l)][ix];m=bank['mass'+str(l)][ix].sum(-1)
        scores=[];energy=[]
        for h in range(32):
            a=nm[:,h]@w[h]
            dx=centered(a)
            scores.append(float((dx[:,0]*dx[:,1]).sum(-1).mean()))
            energy.append(float(np.linalg.norm(a,axis=1).mean()))
        active=[int(j)for j in np.argsort(scores)[::-1][:2]];ctrl=[]
        for j in active:
            ctrl.append(min((k for k in range(32)if k not in active+ctrl),key=lambda k:abs(energy[k]-energy[j])))
        info[str(l)]=dict(heads=active,controls=ctrl,score=scores,norm=energy,mass=m.mean(0).tolist())
        writeout=nm[:,active].reshape(len(ix),-1)@w[active].reshape(-1,4096)
        total=total+writeout
        if l==25:mid=total.copy()
    units={}
    for l in (25,35):
        gu=bank['gu'+str(l)][ix];res=bank['res'+str(l)][ix]
        rms=np.sqrt((res**2).mean(1)+1.5625e-7)
        name_proj=(mid/rms[:,None])*getW(f'model.layers.{l}.post_attention_layernorm.weight')
        # raw linear contribution in the receiver RMS frame; no causal credit without intervention
        w=getW(f'model.layers.{l}.mlp.gate_up_proj.weight')
        v=name_proj@w.T
        raw=centered(gu);pred=centered(v)
        cov=.5*((raw[:,0]*pred[:,1]).mean((0,1))+(raw[:,1]*pred[:,0]).mean((0,1)))
        g,u=np.split(gu,2,1);z=g*expit(g)*u;std=z.std(0)
        score=np.hypot(*np.split(cov,2))*std/(std+np.median(std))
        use=np.argsort(-score)[:64].tolist();ctrl=[]
        rmsZ=np.sqrt((z*z).mean(0));features=np.log(np.stack([rmsZ,std],1)+1e-8)
        for i in use:
            dist=np.linalg.norm(features-features[i],axis=1);dist[use+ctrl]=np.inf
            ctrl.append(int(np.argmin(dist)))
        units[str(l)]=dict(ids=use,ctrl=ctrl,score=score[use].tolist(),g=cov[use].tolist(),u=cov[np.array(use)+13696].tolist())
    return info,units
def design(d,b):
    rows=d['rows'];cases=[];eligible=[i for i,x in enumerate(b)if hit(x,x)]
    for i,r in enumerate(rows):
        if r['form']!=2:continue
        if r['split']=='D'and r['obj']%5!=0:continue
        # Every T object, regardless of accuracy. Labels used only to allocate control donors and score behavior.
        alt=i-i%3+(i+1)%3
        assert len(d['seq'][alt])==len(d['seq'][i])and d['spans'][alt]==d['spans'][i]
        pool=[j for j in eligible if j!=i and j%9==i%9 and d['spans'][j]==d['spans'][i]]
        same=lambda j:bool(set(r['value'].split(','))&set(rows[j]['value'].split(',')))
        def pick(cond):
            y=[k for k in pool if cond(k)]
            return min(y,key=lambda j:(rows[j]['split']!='D',abs(j-i),j),default=-1)
        other=pick(lambda j:not same(j));peer=pick(same)
        rep=next((j for j in [i-3,i-6]if j in eligible),-1)
        word=pick(lambda j:not same(j)and b[j]['tokens'][0]==b[i]['tokens'][0])
        cases.append(dict(seq=i,alt=alt,other=other,peer=peer,rep=rep,word=word,correct=i in eligible))
    return cases
def lock():
    verify(R/'seal.json');d=read(R/'panel.json');b=data('base')
    heads,units=top(d);cases=design(d,b)
    d.update(heads=heads,units=units,cases=cases)
    print([(j,h['heads'])for j,h in heads.items()],[(j,m['ids'][:6])for j,m in units.items()])
    print(len(cases),collections.Counter((x['split'],x['kind'],hit(x,x))for x in b if x['form']==2))
    assert not(R/'lock.json').exists()
    write(R/'test.json',d);write(R/'lock.json',links([R/'test.json',R/'seal.json',R/'base/done.json',R/'cross.md',src/'p4804_lock.py',src/'p4804_run.py']))
if __name__=='__main__':lock()
