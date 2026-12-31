"""Audit native unit operations from stored coefficients and original BF16 weight columns."""
from p4791_design import *
import csv
rows=read(R/'panel.json');tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
def save(f,d):
    with f.open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
def lines(root):return [json.loads(a)for a in (root/'case_results.jsonl').read_text('utf8').splitlines()]
def col(layer,units):
    name=f'model.layers.{layer}.mlp.down_proj.weight'
    folder=MODELS['glm'];file=folder/read(folder/'model.safetensors.index.json')['weight_map'][name]
    with file.open('rb')as f:
        size=int.from_bytes(f.read(8),'little');info=json.loads(f.read(size))[name]
    assert info['dtype']=='BF16'
    raw=np.memmap(file,mode='r',dtype='<u2',offset=8+size+info['data_offsets'][0],shape=tuple(info['shape']))
    return (raw[:,units].astype(np.uint32)<<16).view(np.float32).astype(float)
def hit(v,r):
    if v['stop']=='limit' or '?' in v['text'] or re.search(r'\b(no|not|never)\b',v['text'].lower()):return 'unresolved'
    f=v['form'];words=r['category'].split() if f<2 else r['colors'] if f==2 else r['use'].split()
    if not words:return 'unrated'
    return 'literal' if any(re.search(r'\b'+w+('' if f==3 else r's?\b'),v['text'].lower()) for w in words) else 'unmatched'
def check(root):
    p=root/'glm';d=read(p/'outputs.json');tr=np.load(p/'trace.npz');doc=read(root/'glm.json');upper=doc['upper']
    assert read(p/'plan.json')['seal']==sha(root/'seal.json')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    spec=design(rows,upper);assert len(spec)==len(d)
    keep=tr['keep'].tolist();ix=keep.index(1925);c=keep.index(7888)
    w=col(36,keep);z=tr['z0'].astype(float);a=z[2,:,ix];unit=a[:,None]*w[:,ix]
    nine=[keep.index(x) for x in doc['shared']];full=z[2][:,nine]@w[:,nine].T
    gu=tr['rawGU'];proj=tr['components'].astype(float).sum(1)/tr['rms']
    assert np.max(abs(gu-proj))<.01 and np.max(abs(gu[:,10]-z[1,:,ix]))<.001
    err=[];upstream=[]
    if upper:
        for j in range(29,36):
            h=doc['groups'][str(j)];m=tr['group'+str(j)].astype(float)
            W=col(j,h['G']+h['U']+h['C'])
            allm=np.linalg.norm(m[:,:4]@W[:,:4].T,axis=1)
            expected=np.stack([np.zeros(len(m)),np.linalg.norm(m[:,:2]@W[:,:2].T,axis=1),np.linalg.norm(m[:,2:4]@W[:,2:4].T,axis=1),allm,allm],1)
            e1=abs(allm-m[:,8])/(1+allm);e2=abs(expected[np.arange(len(m)),np.arange(len(m))%5]-m[:,9])/(1+allm)
            upstream.append(float(max(e1.max(),e2.max())))
    for step in range(read(p/'audit.json')['steps']):
        zt=tr[f'z{step}'].astype(float)
        err.append(float(abs(zt[0]*zt[1]-zt[2]).max()))
        init,order=tr[f'index{step}']
        assert list(init)==[j for j,x in enumerate(d) if len(x['tokens'])>step or step==1]
        if step:
            keys=[(d[i]['seq'],*d[i]['tokens'][:step])for i in init]
            assert len(set(zip(keys,order)))==len(set(keys))==len(set(order))==zt.shape[1]
    deltas=tr['delta'];L=tr['labels0'];labs=list(doc['labels']);log=tr['scores'];ids=tr['competitors']
    out=[];norm=[];top=[]
    for n,(v,ref) in enumerate(zip(d,spec)):
        for k in ['row','form','arm','seq','orig']:assert v[k]==ref[k]
        i=v['row'];r=rows[i];f=v['form'];s=v['seq'];b=v['orig'];arm=v['arm'];prompt=r['prompts'][f]
        assert tk.encode(prompt).ids==doc['seq'][s]and tk.decode(v['tokens'],skip_special_tokens=True)==v['text']
        assert v['stop']in ('limit','EOS','boundary') and 1<=len(v['tokens'])==len(v['rival'])==len(v['logit'])==len(v['lp'])<=18
        assert all(l>=u[1]for l,u in zip(v['logit'],v['rival']))
        for k,val in [(v['tokens'][0],v['logit'][0]),v['rival'][0]]:top.append(abs(float(log[n,np.searchsorted(ids,k)])-val))
        goal=0.
        if arm in ('off','ctrl'):goal=np.linalg.norm(unit[s])
        if arm=='nine':goal=np.linalg.norm(full[s])
        if arm=='alone':goal=np.linalg.norm(unit[s]-full[s])
        if arm in ('plus','minus'):goal=np.linalg.norm((2 if arm=='plus' else -2)*w[:,ix]-unit[s])
        if arm in ('rescue','swap'):goal=np.linalg.norm(unit[b]-unit[b+3])
        norm.append(float(abs(goal-deltas[n])/(1+goal)))
        fl,pl=[float(L[n,labs.index(k)])for k in ('flower','plant')]
        post={'off':0.,'nine':0.,'plus':2.,'minus':-2.}.get(arm,a[b]if arm=='rescue'else a[b+3]if arm=='swap'else a[s])
        out.append(dict(case=n,item=n//7,row=i,name=r['name'],group=r['group'],split=r['split'],form=f,arm=arm,prompt=prompt,
            position=len(doc['seq'][s])-1,first=v['tokens'][0],second=v['rival'][0][0],top=v['lead'],runner=tk.decode([v['rival'][0][0]]),logit=v['logit'][0],lead=v['logit'][0]-v['rival'][0][1],
            flower=fl,plant=pl,gap=fl-pl,rawGate=float(gu[s,1]),gate=z[0,s,ix],up=z[1,s,ix],z=a[s],actualZ=post,ctrlGate=z[0,s,c],delta=float(deltas[n]),answer=v['text'],stop=v['stop'],coverage=hit(v,r)))
    stats=dict(run=sha(p/'done.json'),n=len(d),gate=float(abs(gu-proj).max()),step=max(err),direct=float(tr['directError']),norm=max(norm),top=max(top),upstream=upstream,stops=dict(collections.Counter(x['stop']for x in out)))
    assert max(norm+upstream)<.0001 and max(err)<.03 and max(top)<.01 and stats['direct']<.01,stats
    if upper:
        prior=lines(R)[::7];current=out[::7]
        stats['replay']=max(abs(x['logit']-y['logit'])for x,y in zip(prior,current))
        assert stats['replay']<.01 and all(x['first']==y['first']for x,y in zip(prior,current))
    save(root/'cases.csv',out)
    with (root/'case_results.jsonl').open('w',encoding='utf8')as f:
        for v in out:print(json.dumps(v,ensure_ascii=False,allow_nan=False),file=f)
    write(root/'check.json',stats);print(stats)
if __name__=='__main__':check(U if 'upper'in sys.argv else R)
