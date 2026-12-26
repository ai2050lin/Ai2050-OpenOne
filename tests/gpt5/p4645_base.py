from p4643_base import *
import hashlib
Y=P/'p4645'
def key45(x):return hashlib.sha256(('p4645-'+str(x)).encode()).hexdigest()
def prepare45():
    check_write(Y,3<<30)
    assert not (Y/'seal.json').exists() and sha(W/'final.json')=='90be84792da1d0bfea921d5e62b6479342c5713d7e50db02533dbdf6bf769704'
    files=read(W/'seal.json');files.update(read(W/'final.json')['files'])
    tok={k:Tokenizer.from_file(str(h/'tokenizer.json'))for k,h in [('qwen',Q),('glm',G)]}
    fam={o['group']:o['train'] for o in read(A/'panel.json')}
    rows=[];groups=defaultdict(list);skip=0
    for o in read(D/'pool.json'):
        if o['k']!=0:continue
        r={k:o[k]for k in ['names','family','genus','id','gold']}
        r.update(train=fam.get(o['family'],False),outside=o['family'] not in fam)
        name=r['names'][0];genus=name.split(' ')[0]
        assert genus==o['genus'] and len(name.split())==2
        for tag,token in tok.items():
            enc=lambda st:token.encode(st,add_special_tokens=False).ids
            prefix='Species record\n'
            def codes(v):
                seq=[]
                for prompt in ['\nThe typical bloom colour is','\nPetal colour is usually']:
                    ids=token.encode(prefix+v+prompt).ids
                    assert ids==token.encode(prefix).ids+enc(v)+enc(prompt)
                    seq.append(ids)
                return seq
            e=token.encode(prefix+genus).ids;l=token.encode(prefix+name).ids
            assert l[:len(e)]==e and len(l)>len(e)
            r[tag]=dict(s=len(e),e=len(l),ids=codes(name),alias=codes(r['names'][1])if len(r['names'])==2 else [])
        if max(len(u) for tag in tok for u in r[tag]['ids'])>22:skip+=1;continue
        groups[genus,r['qwen']['e'],r['glm']['e']].append(len(rows));rows.append(r)
    pairs=[]
    for v in groups.values():
        if len(v)<2:continue
        v.sort(key=lambda i:key45(rows[i]['id']))
        for i,j in list(zip(v,v[1:]+v[:1]))[:1 if len(v)==2 else len(v)]:
            a,b=rows[i],rows[j]
            assert a['family']==b['family']and a['id']!=b['id']
            for tag in tok:
                l,h=a[tag],b[tag];s,e=l['s'],l['e']
                assert (s,e)==(h['s'],h['e'])and all(x[:s]==y[:s] and x[e:]==y[e:]and x[s:e]!=y[s:e] for x,y in zip(l['ids'],h['ids']))
            pairs.append([i,j])
    pairs.sort(key=key45)
    print('pool',len(rows),skip,Counter((rows[i]['train'],rows[i]['gold']==rows[j]['gold']) for i,j in pairs))
    for field in ['id','genus','family']:
        assert not {o[field]for o in rows if o['train']}&{o[field]for o in rows if not o['train']}
    write(Y/'panel.json',dict(rows=rows,pairs=pairs))
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    for p in [Y/'protocol.md',Path(__file__),W/'final.json',Y/'panel.json']:files[str(p.relative_to(ROOT))]=sha(p)
    write(Y/'seal.json',files);print(mem())
def verified45(k):
    p=Y/k
    for f,h in read(p/'done.json').items():assert sha(p/f)==h,f
    return p
def launch45(fn):
    old.L=Y
    log=s.log
    def monitor(x,y):
        t.cuda.empty_cache();log(x+' rss-free-commitMiB='+str(mem()),y)
    s.log=monitor
    def run():
        for k,h in read(Y/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in Y.parent.parent.glob('p4645*.py')};write(f,p)
        assert len(s.cols)==11 and s.cols==read(R/(s.tag+'.json'))['colors']
        s.init_scores();fn(read(Y/'panel.json'),28 if s.tag=='qwen'else 26)
    old.start(run)
if __name__=='__main__':prepare45()
