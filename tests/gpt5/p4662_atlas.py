"""P4662. Descriptive alignment only, already-open P4660 natural states."""
from pathlib import Path
import json, os, hashlib
import numpy as np
from deploy.storage_policy import check_write
root=Path(__file__).resolve().parents[2]
src=root/'tests/gpt5/result/p4660'
out=src.parent/'p4662'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False)+'\n','utf8')
def setup():
    check_write(out,64<<20)
    out.mkdir(exist_ok=True)
    hashes=read(src/'final.json')['files']
    def audit(p):
        assert sha(p)==hashes[str(p.relative_to(root)).replace('/','\\')],p
        return read(p)
    items=audit(src/'pairs.json')
    rows={name:audit(src/(name+'.json')) for name in ['qwen','glm']}
    assert len(items)==128 and len({x['index'] for x in items})==128
    idx=np.array([x['index'] for x in items])
    ids={}
    for name,rr in rows.items():
        assert len(rr)==331*4
        for lang in range(2):
            ids[name,lang]=[]
            for x in items:
                k=(lang*331+x['index'])*2
                r,s=rr[k:k+2]
                a=r['ids'][r['start']:r['end']]
                assert r['text'].split('\n')[1]==s['text'].split('\n')[1]==x['names'][lang]
                assert a==s['ids'][s['start']:s['end']] and a
                ids[name,lang].append(a)
        folder=src/(name[0]+'2')
        for k,v in audit(folder/'done.json').items():assert sha(folder/k)==v
        y=np.load(folder/'scores.npy')[:,idx]
        assert (y.argmax(-1)==np.array([x['gold'] for x in items])[None,:,None]).all()
    return items,idx,ids
def matching(items,ids):
    controls=[]
    for l in range(2):
        form=[ids[k,l] for k in ['qwen','glm']]
        eligible={}
        for i,t in enumerate(items):
            p=i^1
            assert t['group']==items[p]['group'] and t['gold']==items[p]['gold']
            def matched(j):
                return all(len(w[i])==len(w[j]) and not set(w[i]).intersection(w[j]) for w in form)
            if not matched(p):continue
            c=[j for j,u in enumerate(items) if t['group']!=u['group'] and t['gold']==u['gold'] and matched(j)]
            if c:eligible[i]=c
        controls.append(eligible)
    return controls
keys=['name_E','name_0_4','name_4_8','question_0_4','question_4_8','question_B13']
def matrices(tag,idx):
    f=src/(tag[0]+'2')
    def arr(key):
        a=np.load(f/(key+'.npy'),mmap_mode='r')
        return a.reshape(2,331,2,*a.shape[1:])
    def cosine(a):
        x=np.asarray(a,dtype=np.float64)
        x=np.stack([x[:,idx]-x.mean(1,keepdims=True),x[:,idx]])
        x=x.transpose(0,1,3,2,4)
        n=np.linalg.norm(x,axis=-1,keepdims=True)
        assert np.isfinite(x).all() and (n>0).all()
        u=x/n
        return u@u.swapaxes(-1,-2)
    a,b,c=[arr(k) for k in ('h0','h4','h8')]
    assert np.array_equal(a[:,:,0,0],a[:,:,1,0])
    res=[cosine(a[:,:,:,0])]
    for pos in (0,-1):
        for before,after in ((a,b),(b,c)):
            res.append(cosine(after[:,:,:,pos].astype('d')-before[:,:,:,pos]))
    res.append(cosine(arr('write')[:,:,:,-1]))
    return np.stack(res,axis=3)
def compute():
    items,idx,ids=setup()
    ctr=matching(items,ids)
    common=sorted(set(ctr[0])&set(ctr[1]))
    strict={i:sorted(set(ctr[0][i])&set(ctr[1][i])) for i in common}
    strict={k:v for k,v in strict.items() if v}
    bank={}
    report={}
    for tag in ('qwen','glm'):
        bank[tag]=matrices(tag,idx)
        mat=bank[tag][0]
        report[tag]={}
        for l in range(2):
            for mode,ix in [('matched',sorted(ctr[l])),('common',common),('strict',sorted(strict)),('raw',sorted(strict))]:
                label=['en','zh'][l]+'_'+mode
                if not ix:
                    report[tag][label]=None
                    continue
                def unpack(i):
                    edges=bank[tag][int(mode=='raw'),l,:,:,i]
                    donors=(strict if mode in ('strict','raw') else ctr[l])[i]
                    return edges[:,:,i^1]-edges[:,:,donors].mean(-1)
                delta=np.stack([unpack(i) for i in ix])
                report[tag][label]=dict(n=len(ix),classes=len({items[i]['group'] for i in ix}),
                    pairs=len({i//2 for i in ix}),mean=delta.mean((0,1)).tolist(),per_prompt=delta.mean(0).tolist(),
                    median=np.median(delta.mean(1),axis=0).tolist(),positive=(delta.mean(1)>0).sum(0).tolist())
        report[tag]['rice_english']={items[i]['names'][1]:mat[0,:,:,0,i].mean(0).tolist() for i in [1,48,12]}
    save(out/'index.json',dict(items=items,controls=ctr,common=common,strict=strict,keys=keys,
        dims=['centered_raw','name_language_en_zh','question_standard_typical','keys','target','other']))
    save(out/'summary.json',report)
    np.savez_compressed(out/'maps.npz',**bank)
    save(out/'audit.json',dict(source=sha(src/'final.json'),script=sha(Path(__file__)),files={n:sha(out/n) for n in ('summary.json','index.json','maps.npz')}))
    print(keys)
    for tag,d in report.items():
        for k,v in d.items():
            if k=='rice_english':print(k,{j:np.round(a,3).tolist()for j,a in v.items()})
            elif v:print(tag,k,v['n'],v['classes'],np.round(v['mean'],4),v['positive'])
if __name__=='__main__':compute()
