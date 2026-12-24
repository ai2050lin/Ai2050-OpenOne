from p4590_compare import *
import hashlib
P90=D
D=P/'p4592'
prior='4bc03954bce6d0032b7056f6890fd7b349835c3a7f02e5a4f46899e5effa5fdc'
def guard():
    check90();check(P90/'final.json',prior)
    for k,h in jsonread(P90/'final.json')['files'].items():
        if k.endswith('.py')or 'kv1/' in k or k.endswith(('panel.json','seal.json')):check(ROOT/k,h)
def key(s):return hashlib.sha256(('P4592/'+s).encode()).hexdigest()
def dc(y):return y-y.mean(1,keepdims=True)-y.mean(2,keepdims=True)+y.mean((1,2),keepdims=True)
def spec(z,f,scalar=True):
    # matrix dimensions are 1,2. Use independent singular values per channel.
    y=z.astype(float)
    if y.ndim==3:y=y[...,None]
    n=y.shape[1];v=dc(y)
    s=np.linalg.svd(v.transpose(0,3,1,2),compute_uv=False)
    en=(s*s).sum(1)
    tot=((y-y.mean((1,2),keepdims=True))**2).sum((1,2,3))
    wt=weights9(np.array(f))
    def ratio(x,b):return ci((wt@x)/np.maximum(1.e-30,wt@b))
    r=dict(n=len(f),families=len(set(f)),share=ratio(en.sum(1),tot),tails=[ratio(en[:,i:].sum(1),en.sum(1)) for i in range(1,n-1)])
    if scalar:
        r.update(reject=[int((s[:,0,i]>2*n*.0002).sum())for i in range(1,n-1)],med=np.median(s[:,0],0).tolist())
    return r,s
def old():
    z=np.load(P90/'kv1/local/scores.npz');q=jsonread(P90/'kv1/local/cases.json')
    use={ (a['recipient'],a['arm']):i for i,a in enumerate(q) }
    obj=4*E[:,None]+np.arange(4)
    j=np.array([[[use[int(i),x+y]for y in 'RTW']for x in 'RTW']for i in obj.ravel()])
    return z['y'][j].astype(float)
def init():
    guard();z=old();f=np.repeat(fam9[E],4)
    s,S=spec(z[...,8]-z[...,7],f);h,_=spec(cent(z),f,False)
    save(D/'nine.json',dict(redPurple=s,eleven=h))
    np.savez(D/'nine.npz',scores=z,s=S,ids=np.repeat([test[i]['id']for i in E],4))
    print(s,h)
    pool=jsonread(P89/'pool.json')['rows']
    table={v['id']:v for v in pool}
    valid0=[v for v in pool if v['clean']and all(2<=len(a)<=11 for a in v['token'])and v['family']not in set(fam9)]
    gen=defaultdict(list);fg=defaultdict(list)
    for v in valid0:gen[v['genus']].append(v['id'])
    for g,q in gen.items():
        if len(q)>=3:fg[table[q[0]]['family']].append(g)
    fs=sorted(fg,key=key);need(len(fs)==48,'families')
    frames=[('Plant catalog.\nSpecies\n','\nTypical blossom color: "'),('Plant listing.\nSpecies\n','\nTypical bloom color: "')]
    groups=[];rows=[];tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    def group(split,ids):
        idx=len(groups);g=[table[x]for x in ids];pre,post=frames[int(split=='test')]
        need(len(set(ids))==3,'unique')
        for v in g:
            for j,w in enumerate(v['names']):
                text0=pre+w+post;ids0=tk.encode(text0).ids;n=len(v['token'][j])
                need(len(ids0)==12+n and ids0[5:-7]==v['token'][j]and n<=11,'span')
                rows.append(dict(id=v['id'],group=idx,text=text0,ids=ids0,start=5,end=5+n,form=j))
        groups.append(dict(ids=ids,family=g[0]['family'],split=split,names=[v['names']for v in g],gold=[v['gold']for v in g]))
    for a,c,w in doc['triples']:group('old',[a,w,c])
    for i,fa in enumerate(fs):
        g=min(fg[fa],key=key);group('dev' if i<24 else 'test',sorted(gen[g],key=key)[:3])
    need(len(groups)==74 and not (set(fs)&set(fam9)),'split')
    for j,r in enumerate(rows[:156]):
        v=next(x for x in jsonread(P90/'panel.json')['rows']if x['id']==r['id']and x['form']==r['form']and x['frame']==0)
        need(v['ids']==r['ids'],'old prompt')
    save(D/'panel.json',dict(groups=groups,rows=rows,frames=frames,protocol=sha(D/'protocol.md'),parent=prior))
    print(len(groups),len(rows),len(set(v['id']for v in rows)),max(len(v['ids'])for v in rows),sha(D/'panel.json'))
def idx(split):
    g=jsonread(D/'panel.json')['groups'];return np.array([i for i,r in enumerate(g)if r['split']==split])
def donors(g,j):
    return 6*g+np.array([j,1-j,3-j,2+j,4+j,5-j])
def stage(name,fn,**extra):
    guard();p=initial82(name)
    need(ix['snapshot']==p['snapshot']and ix['choices']==p['choices'],'snapshot')
    p.update(phase=4592,parent=prior)
    p['design']=dict(protocol=sha(D/'protocol.md'),panel=sha(D/'panel.json'),offline=True,precision='FP32',**extra)
    for f in Path(__file__).parent.glob('p4592_*.py'):p['code'][f.name]=sha(f)
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,fn)
def verify92(name):
    d=D/name/'local';i=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(i['state']=='completed'and p['phase']==4592 and p['snapshot']==ix['snapshot']and p['offline']and p['parent']==prior,'provenance')
    check(d.parent/'offline_plan.json',i['plan'])
    for k,h in i['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    for k in ['panel','protocol']:check(D/(k+('.md' if k=='protocol' else '.json')),p['design'][k])
    return d
if __name__=='__main__':init()
