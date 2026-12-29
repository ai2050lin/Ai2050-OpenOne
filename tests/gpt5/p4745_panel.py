"""Old P4744 reference cohort under changed prompts, novel species and stress cohort."""
from p4744_predict import *
old44=R;R=P/'p4745'
def pack():
    prev=read(old44/'groups.json');rng=np.random.default_rng(4745)
    used={n.casefold() for d in (old43,old44)for g in read(d/'groups.json')for r in g for n in r['names']}
    fresh=[];buckets=defaultdict(list)
    for r in read(p30/'screen.json'):
        names=[r['n'],r['alias']]
        if any(n.casefold()in used for n in names):continue
        used.update(n.casefold()for n in names)
        buckets[r['gold']].append(dict(names=names,id=r['id'],domain='plant',family=r['family'],gold=vocab.index(r['gold'])))
    for z in buckets.values():
        rng.shuffle(z)
        fresh.extend([z[i:i+4]for i in range(0,len(z)-3,4)])
    rng.shuffle(fresh)
    # Alternate two same-color pairs of different colors. Qualification is measured before this prompt.
    pool=[r for g in prev for r in g]
    hit=[];margin=[];damage=[]
    for tag in MODELS:
        d=old44/tag;ls=read(d/'arms.json');scores=np.load(d/'scores.npz')['logits']
        nat=scores[ls.index('free_own')];drop=scores[ls.index('free_omit')]
        corr=nat.argmax(1).reshape(-1,2)==np.array([r['gold']for r in pool])[:,None]
        hit.append(corr.all(1))
        damage.append(((nat.argmax(1)!=drop.argmax(1)).reshape(-1,2)&corr).any(1))
        gap=np.sort(nat,axis=1)[:,-2:];margin.append((gap[:,1]-gap[:,0]).reshape(-1,2).min(1))
    n=sum(np.array(x,int)for x in hit)
    cost=np.array(margin).mean(0)-np.array(damage).sum(0)*2
    extra=[]
    for dom in ('object','plant'):
        bins=defaultdict(list)
        for j in sorted(range(len(pool)),key=lambda i:(-n[i],cost[i])):
            if n[j]>=2 and pool[j]['domain']==dom:bins[pool[j]['gold']].append(pool[j])
        while sum(len(b)>=2 for b in bins.values())>=2:
            l,r=sorted(bins.values(),key=len,reverse=True)[:2]
            extra.append([l.pop(0),r.pop(0),l.pop(0),r.pop(0)])
    rng.shuffle(extra)
    print(len(prev),len(fresh),len(extra),flush=True)
    for cohort in [prev,fresh,extra]:
        assert len({x['id']for g in cohort for x in g})==4*len(cohort)
    write(R/'sizes.json',[len(prev),len(fresh),len(extra)])
    return prev+fresh+extra
def make45(t,g):
    rows=[];tok=Tokenizer.from_file(str(MODELS[t]/'tokenizer.json'))
    for j,items in enumerate(g):
        for u,x in enumerate(items):
            role='flower'if x['domain']=='plant'else 'object'
            for f,n in enumerate(x['names']):
                a,b,c=[('Entry: ','\nThe usual ',' color is "'),('Species or item: ','\nCommon ',' hue: "')][j%2]
                s=a+n+b+role+c;enc=tok.encode(s)
                def span(l,r):return [i for i,(y,z)in enumerate(enc.offsets)if l<z and r>y]
                N=span(len(a),len(a+n));pos=span(len(a+n+b),len(a+n+b+role))
                assert N and pos and N[-1]<pos[0]<len(enc.ids)-1
                rows.append(dict(group=j,obj=u,form=f,frame=j%2,name=n,text=s,N=N,R=pos,ids=enc.ids,
                                 domain=x['domain'],family=x['family'],gold=x['gold'],id=x['id']))
    assert all(len({tuple(x['ids'])for x in rows[j:j+8]})==8 for j in range(0,len(rows),8))
    prev=read(old43/f'{t}.json')
    assert describe(t)==prev['model']
    print(t,len(rows),max(len(x['ids'])for x in rows),rows[0])
    write(R/f'{t}.json',dict(rows=rows,cols=prev['cols'],model=prev['model']))

if __name__=='__main__':
    check_write(R,12<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    g=pack();write(R/'groups.json',g)
    for k in MODELS:make45(k,g)
    if 'seal'in sys.argv:
        paths=[*src.glob('p4745*.py'),R/'protocol.md',*R.glob('*.json'),old44/'final.json',old44/'verified.json',objects,p30/'screen.json']
        hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
        for k,h in {**read(old44/'seal.json'),**read(old44/'final.json')['sha256']}.items():
            if k.endswith('.py')or ('p4744\\'in k and Path(k).name in ['scores.npz','arms.json','groups.json','angle.npz','early.npz','qwen.json','glm.json','llama.json','state.npz']):
                assert sha(ROOT/k)==h,k
                hashes[k]=h
        write(R/'seal.json',hashes)
