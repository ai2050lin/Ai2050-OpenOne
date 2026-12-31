"""Reconstruct discovery, trigger, donor routing and intervention norm independently from native traces."""
from p4788_stats import *
def read_down(tag,ids):
    folder=MODELS[tag]
    name=f"model.layers.{describe(tag)['blocks']-4}.mlp.down_proj.weight"
    file=folder/read(folder/'model.safetensors.index.json')['weight_map'][name]
    with file.open('rb')as f:
        size=int.from_bytes(f.read(8),'little')
        info=json.loads(f.read(size))[name]
    assert info['dtype']=='BF16'
    raw=np.memmap(file,mode='r',dtype='<u2',offset=8+size+info['data_offsets'][0],shape=tuple(info['shape']))
    return (raw[:,ids].astype(np.uint32)<<16).view(np.float32).astype(float)
def audit(tag):
    p=R/tag;tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    doc=read(R/(tag+'.json'))
    assert sha(R/'seal.json')==read(p/'plan.json')['seal']
    assert all(tk.encode(v).ids==doc['seq'][i] for i,v in enumerate(texts))
    d=data(tag);assert len(d)==5058
    assert not {r['name'] for r in rows if r['split']=='fit'}&{rows[i]['name']for i in test}
    for i,q in enumerate(d):
        assert len(q['tokens'])==len(q['rival'])==len(q['lp'])==len(q['logit'])<=18
        assert q['text']==tk.decode(q['tokens'],skip_special_tokens=True)
        assert q['lead']==tk.decode(q['tokens'][:1],skip_special_tokens=True)
        assert q['stop']in ('EOS','boundary','limit')
        if q['stop']=='limit':assert len(q['tokens'])==18
        assert all(u>=v[1] for u,v in zip(q['logit'],q['rival']))
        assert max(q['lp'])<1e-4
        r=rows[q['row']];a=r['task'];arm=q['arm']
        if q['style']=='qa':
            t0=next((j for j in range(1,len(q['tokens']))if re.search(r'(?:^|\s)(?:a|an|is|are|the|(?:kind|type|form|species|class|sort) of)$',
              tk.decode(q['tokens'][:j],skip_special_tokens=True).strip().lower())),None)
        else:t0=1 if len(q['tokens'])>1 and suffix(a,q['lead'])else None
        assert t0==q['trigger'],i
        if 'source'in q:
            u=d[q['source']];j=u['row']
            assert u['style']=='donor' and u['arm']=='natural'
            assert j==(r['id']if arm=='self'else r[arm])
            assert rows[j]['task']==a and (rows[j]['value']==r['value'])==(arm!='other')
            assert bool(q.get('applied'))==bool(t0 and suffix(a,u['lead']))
    for i in test:
        assert len({rows[rows[i][k]]['name']for k in ('same','second','other')}|{rows[i]['name']})==4
    m=np.load(p/'lock.npz');tr=np.load(p/'trace.npz')
    assert sha(p/'lock.npz')==read(p/'lock.json')['sha']
    err=[]
    for a in range(3):
        ix=[j for j,v in enumerate(m['fit']) if rows[v]['task']==a]
        assert all(rows[m['fit'][j]]['split']=='fit'for j in ix)
        z=m['zfit'][ix].astype(float);z-=z.mean(0)
        est=(z.mean(1)*m['read'][ix]).mean(0)
        err.append(float(abs(est-m['scores'][a]).max()))
        assert set(m['groups'][a])==set(np.argsort(-est)[:64])
        assert len(set(m['ctrl'][a]))==64 and not set(m['ctrl'][a])&set(m['groups'].flatten())
    assert max(err)<1e-4
    cols=tr['keep'];where={int(u):k for k,u in enumerate(cols)}
    W=read_down(tag,cols)
    assert abs(np.linalg.norm(W,axis=0)-m['norm'][cols]).max()<.0001

    z1=tr['z1'][2];lookup1=dict(zip(*tr['index1']))
    total=read(p/'audit.json')['steps'];amp=[];mult=[];check=[];same=0;ns=0
    for j in range(total):
        z=tr['z'+str(j)];ids,idx=tr['index'+str(j)];v=tr['labels'+str(j)]
        assert ids.tolist()==[k for k,q in enumerate(d)if j<2 or j<len(q['tokens'])]
        assert np.isfinite(z).all()and np.isfinite(v).all()
        mult.append(float(np.max(abs(z[0]*z[1]-z[2]))))
        a1=tr['dose'+str(j)]
        history={};want=np.zeros(len(ids));active={};sources={}
        for r,(i,l)in enumerate(zip(ids,idx)):
            q=d[i];arm=q['arm'];a=rows[q['row']]['task']
            key=(q['seq'],*q['tokens'][:j])
            assert history.setdefault(int(l),key)==key
            if j<len(q['tokens']):
                check.append(float(v[r].max()-q['logit'][j]))
            flag=(j==0 and arm in ('open','both','self','same','second','other','energy')) or (q['trigger']==j and arm not in ('natural','open'))
            if not flag:continue
            mode='old' if arm=='old' else 'diff' if j and q.get('applied') else 'zero'
            active.setdefault((a,mode),[]).append(r)
            if mode=='diff':sources[r]=lookup1[q['source']]
        for (a,mode),ix in active.items():
            jj=[where[u]for u in m['old'if mode=='old'else 'groups'][a]]
            signal=z[2,idx[ix]][:,jj].astype(float)
            if mode=='diff':signal-=z1[[sources[v]for v in ix]][:,jj]
            want[ix]=np.linalg.norm(signal@W[:,jj].T,axis=1)
            ns+=len(ix)
        amp.append(float(np.max(abs(a1-want)/(1+want))))
    assert max(mult)<.03 and max(amp)<.0001 and max(check)<.003
    for kind in ('qa','stem'):
        g=table(d,kind)
        for i in g:
            x=g[i]
            for k,y in x.items():
                if k=='donor':continue
                b=x['open'if k in ('both','self','same','other','second')else 'natural']
                if k in ('energy','open'):continue
                stop=b['trigger']or len(b['tokens'])
                assert b['tokens'][:stop]==y['tokens'][:stop] and b['trigger']==y['trigger']
                same+=1
    st=read(p/'stats.json')
    assert len(set(rows[i]['name'] for i in st['main']['matched']))==st['main']['n']
    return dict(raw=sha(p/'done.json'),groups=sha(p/'lock.npz'),run=sha(p/'plan.json'),cases=len(d),steps=total,
       rediscovery=max(err),amplitude=max(amp),mult=max(mult),scoreGap=max(check),matchedPrefixes=same,patchCount=ns)
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    ans={}
    for tag in sys.argv[1:] or MODELS:
        ans[tag]=audit(tag);print(tag,str(ans[tag])[224:])
    if not sys.argv[1:]:write(R/'audit.json',ans)
