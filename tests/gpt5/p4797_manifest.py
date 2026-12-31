from p4797_map import *
def rope(x,pos):
    x=x.astype(float).copy()
    a=np.asarray(pos)[...,None]*10000**(-np.arange(32)/32)
    v=x[...,:64:2]+1j*x[...,1:64:2]
    v*=np.exp(1j*a)
    x[...,:64:2]=v.real;x[...,1:64:2]=v.imag
    return x
def verify_grid(d,g):
    from scipy.special import logsumexp,expit
    f=np.load(R/'route/qkv.npz');z=np.load(R/'route/trace.npz')['grid']
    q,k,v,h,mask=[f[x]for x in ['q','k','v','h','mask']]
    errors=[]
    for i,group in g.items():
        r=group['natural'];b=r['base'];last=r['position'];opp=r['trace']['opposite'];don=r['trace']['foreign']
        assert np.flatnonzero(mask[b]).tolist()==d['spans'][r['seq']]
        idx=np.flatnonzero(mask[b]);other=np.setdiff1d(np.arange(last+1),idx)
        loc=np.flatnonzero(mask[don])
        points=np.linspace(0,len(loc)-1,len(idx))if len(idx)>1 else [(len(loc)-1)/2]
        key=np.stack([np.interp(points,np.arange(len(loc)),x)for x in k[don,loc].T],axis=1)
        def scores(a,t,p,j):return rope(q[a],p)@rope(t,j).T/np.sqrt(128.)
        logits=scores(b,k[b,:last+1],last,np.arange(last+1))
        errors.append(abs(np.exp(logits-logsumexp(logits,axis=1,keepdims=True))@v[b,:last+1]-h[b]).max())
        L=logsumexp(logits[:,other],axis=1)
        end=g[i^1]['natural']['position'];non=np.setdiff1d(np.arange(end+1),idx)
        L1=logsumexp(scores(opp,k[opp,non],end,non),axis=1)
        for m,switch in enumerate(['','q','k','l','qk','ql','kl','qkl']):
            n=logsumexp(scores(opp if 'q'in switch else b,key if 'k'in switch else k[b,idx],last,idx),axis=1)
            l=L1 if 'l'in switch else L
            errors.append(abs(np.stack([n,l,expit(n-l)],1)-z[r['row'],m]).max())
    e=float(max(errors));assert e<.01,e
    return round(e,7)
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv)
    for f in ['seal.json','lock.json']:verify(R/f)
    for f,h in read(prior/'final.json')['sha256'].items():assert sha(ROOT/f)==h,f
    d=read(R/'test.json');p=read(R/'panel.json');st=read(R/'stats.json');mp=read(R/'map.json')
    b=verified('base');v=verified('route');g=load_cases()
    assert not st['fail']and len(g)==76 and len(b)==1360 and len(v)==1428
    assert d['teams']==json.loads(json.dumps(select(p)))
    assert choices(b,p)[0]==d['pairs']and len(d['pairs'])==38
    assert max(read(R/'base/audit.json')['checks']+read(R/'route/audit.json')['checks'])<.1
    assert max(st['errors'].values())<.01 and st['errors']['equal']<1e-4
    rows=[json.loads(x)for x in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    off=len(rows);assert off==len(b)+len(v)
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    for x,t in zip(rows,b+v):
        assert x['trace']==t
        if x['stage']=='base':continue
        a=b[x['seq']]
        assert x['answer']==tok.decode(a['tokens'][:a['at']]+t['tokens'])
        assert x['held']==(parse(x['answer'],t['stop'])[::2]==([a['label']],'single'))
        assert abs(x['margin']-(x['score']-x['against']))<1e-5
        if x['arm']=='natural':assert t['tokens']==a['tokens'][a['at']:] and t['stop']==a['stop']
    for scope,ids in st['groups'].items():
        for arm,r in st['summary'][scope]['arms'].items():
            take=[i for i in ids if arm in g[i]]
            assert len(take)==r['n']and sum(g[i][arm]['held']for i in take)==r['held']
            assert sum(g[i][arm]['held'] and g[i+1][arm]['held']for i in take if not i%2)==r['both']
            injury='off'if arm in ('restoreV','alias','wrong')else 'erase'if arm in ('only','onlyCtrl','vAlias','vWrong')else None
            if injury:
                assert sum(g[i][arm]['held']-g[i][injury]['held']for i in take)==r['rescue']-r['harm']
    for f,n in dict(units=384,nodes=192*297,grid=76*4*8,competition=76*4,profile=192,natural=1360,responses=1428).items():
        with (atlas/(f+'.csv')).open(encoding='utf-8-sig',newline='')as stream:assert len(list(csv.DictReader(stream)))==n
    err=verify_grid(d,g)
    obj=dict(phase=4797,model=d['model'],local=True,offline=True,glm_8cell_cpu_max_abs=err,stats=st,diagnostics=mp,
        identity=dict(eligibleRoots=1,required=59,passConfirmed=False),claim='Conditional name reading. No selective MLP group or general alias binding established.',script='p4797_manifest.py verify weights')
    print('CPU grid error',err)
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve() in (R/'final.json',R/'conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4797*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
