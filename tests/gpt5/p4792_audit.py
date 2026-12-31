from p4792_panel import *
from p4788_judge import judge,locate
import csv,json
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

def save(p,d):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in d for k in row)));w.writeheader();w.writerows(d)
def lines(p):return [json.loads(x)for x in (p/'case_results.jsonl').read_text('utf8').splitlines()]
def blocks(p):
    d={}
    for x in lines(p):d.setdefault(x['seq'],{})[x['arm']]=x
    return d
rows=read(R/'panel.json')
def audit(tag):
    p=R/tag;doc=read(R/(tag+'.json'));tk=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    assert read(p/'plan.json')['seal']==sha(R/'seal.json')
    a=read(p/'outputs.json');spec=design(rows);assert len(a)==len(spec)
    prev={x['seq']:x for x in read(old/tag/'outputs.json')if x['arm']=='natural'}
    t=np.load(p/'trace.npz');cand=t['candidates'];score=t['scores'];keep=list(t['keep'])
    w=read_down(tag,keep);g,u,z=t['z0'].astype(float)
    o=np.load(old/tag/'lock.npz');fids=o['fit'];data=read(old/'panel.json')
    assert not set(x['name']for x in rows)&set(data[i]['name']for i in fids)
    assert z.shape[0]==len(rows)*2
    errors=[];tests=read(p/'audit.json');errmax=float(np.max(abs(g*u-z)))
    for step in range(tests['steps']):
        ix,idx=t[f'index{step}'];assert list(ix)==[i for i,y in enumerate(a)if len(y['tokens'])>step or step==1]
        hist=[(a[i]['seq'],*a[i]['tokens'][:step])for i in ix]
        assert len(set(hist))==len(set(zip(hist,idx)))==len(set(idx))
    wanted=np.zeros(len(a));sim=np.zeros(len(a));inter=[]
    for val,h in doc['groups'].items():
        x=o['zfit'].astype(float);m=[i for i,j in enumerate(fids) if data[j]['value']==val]
        other=[i for i,j in enumerate(fids) if data[j]['task']==h['task'] and i not in m]
        y=((x[m]-x[other].mean(0))*o['read'][m,None]).mean(0).min(0)
        assert set(h['units'])==set(np.argsort(-y)[:32])
        assert len(set(h['ctrl']))==32 and not set(h['ctrl'])&set(h['units'])
        ids=[keep.index(k)for k in h['units']];ctrl=[keep.index(k)for k in h['ctrl']]
        j=[j for j,v in enumerate(a) if rows[v['row']]['value']==val]
        s=np.array([a[k]['seq']for k in j]);b=np.array([a[k]['source']for k in j])
        v=z[:,ids]@w[:,ids].T;vc=z[:,ctrl]@w[:,ctrl].T
        norm=lambda v:np.linalg.norm(v,axis=1)
        true=np.stack([norm(v[s]),norm(vc[s]),norm(v[b])],1)
        errors.append(float((abs(true-t['norms'][j])/(1+true)).max()))
        sim[j]=(v[s]*v[b]).sum(1)/true[:,0]/true[:,2]
        for l,k in enumerate(j):
            arm=a[k]['arm']
            if arm in ['off','control']:wanted[k]=true[l,0]
            if arm in ['same','paraphrase','other']:
                wanted[k]=np.linalg.norm(v[s[l]]-true[l,0]/true[l,2]*v[b[l]])
            if arm=='cross':
                r=rows[rows[a[k]['row']]['cross']];kk=[keep.index(q)for q in doc['groups'][r['value']]['units']]
                wanted[k]=np.linalg.norm(w[:,kk]@z[s[l],kk])
    amp=float(np.max(abs(wanted-t['change'])/(1+wanted)));replay=[];hits=0;out=[];diff=[]
    for j,(y,sp)in enumerate(zip(a,spec)):
        assert all(y[k]==sp[k]for k in ['seq','source','arm','row'])
        s=y['seq'];r=rows[y['row']];meta=doc['meta'][s];text=meta['prompt']+meta['history']
        assert tk.encode(meta['prompt']).ids+meta['prefix']==doc['seq'][s]
        assert len(y['tokens'])==len(y['logit'])==len(y['lp'])==len(y['rival'])<=20
        assert tk.decode(y['tokens'],skip_special_tokens=True)==y['text']
        assert y['stop']in ['boundary','EOS','limit']and all(k>=t2[1] for k,t2 in zip(y['logit'],y['rival']))
        if y['arm']=='natural' and meta['original']is not None:
            prevy=prev[meta['original']];n=len(prevy['tokens'])-1
            assert prevy['tokens'][:1]==meta['prefix']
            if n:
                replay.append(abs(prevy['logit'][1]-y['logit'][0]))
                hits+=int(prevy['tokens'][1:]==y['tokens'][:n])
                if prevy['tokens'][1]!=y['tokens'][0]:diff.append(s)
        for tid,l in [(y['tokens'][0],y['logit'][0]),y['rival'][0]]:errors.append(abs(float(score[j,np.searchsorted(cand,tid)])-l))
        out.append(dict(case=j,model=tag,block=doc['model']['blocks']-4,row=r['id'],seq=s,name=r['name'],task=r['task'],value=r['value'],legacy=r['old']>=0,
            form=s%2,prompt=text,history=len(meta['prefix']),position=len(doc['seq'][s])-1,arm=y['arm'],source=y['source'],first=y['tokens'][0],word=y['lead'],second=tk.decode([y['rival'][0][0]]),
            lead=y['logit'][0]-y['rival'][0][1],response=y['text'],stop=y['stop'],label=judge(r,y),onset=locate(r,y,tk),size=float(t['norms'][j,0]),delta=float(t['change'][j]),cos=sim[j]if y['arm']in ['other','same','paraphrase']else None))
    result=dict(tag=tag,run=sha(p/'done.json'),n=len(out),stops=dict(collections.Counter(x['stop']for x in out)),step=errmax,zero=float(t['zeroErr']),topNorm=max(errors),scale=amp,
       nativeMax=max(tests['checks']),overlap=len(replay),replay=max(replay),samePrefix=hits,firstMismatch=diff)
    print(result);assert max(errors)<.01 and max(amp,*errors[:18])<.0001 and errmax<.03 and not diff and max(replay)<.01
    save(p/'cases.csv',out)
    with (p/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for x in out:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=fp)
    write(p/'check.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:audit(tag)
