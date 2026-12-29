"""Disjoint English names and a fixed diagnostic cohort from P4734."""
from p4734_panel import *
old34=R
R=P/'p4735'
objects=P/'p4671/panel.json'
def select():
    base=read(old34/'glm.json')['rows'];prior=read(old33/'qwen.json')
    banned={v['name'].casefold() for v in base+prior['rows']+prior['train']}
    new=[v for v in read(objects)if v['domain']=='object'and v['names'][0].casefold() not in banned]
    rng=np.random.default_rng(4735)
    sel=[new[i]for i in rng.permutation(len(new))[:320]]
    old=np.load(old34/'glm/scores.npz')['logits'][0]
    stable=np.load(old34/'glm_signed.npz')['clean2_stable']
    oldidx=[956,960,1004];controls=[]
    for i in oldidx:
        candidates=[j for j in range(740,1048,2) if j not in oldidx+controls and all(stable[k]==-1 and old[k].argmax()==base[k]['gold']and np.sort(old[k])[-1]>np.sort(old[k])[-2]for k in [j,j+1])]
        controls+=sorted(candidates,key=lambda j:(base[j]['gold']!=base[i]['gold'],abs(len(base[j]['N'])-len(base[i]['N'])),j))[:3]
    for j in oldidx+controls:
        r=base[j];sel.append(dict(names=[r['name']],gold=r['gold'],family=r['family'],old=j))
    assert len(set(v['names'][0]for v in sel))==332
    return sel
def panel(tag,pool):
    old=read(old34/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'));rows=[]
    for i,item in enumerate(pool):
        n=item['names'][0]
        for p in range(2):
            for q in range(2):
                a=['Field notes.\nSubject: ','Describe the following in one word.\nFor '][p]
                b=['\nTypical color of the ',' the usual color of the '][q]
                c=[' in one word: "',' is "'][q]
                text=a+n+b+'object'+c;enc=tok.encode(text)
                def span(lo,hi):return [j for j,(l,r)in enumerate(enc.offsets)if r>lo and l<hi]
                N=span(len(a),len(a+n));role=span(len(a+n+b),len(text)-len(c))
                assert N and role and role[-1]<len(enc.ids)-1 and N[-1]<role[0]
                v=item.get('old',-1)
                if v>=0 and p==q:assert enc.ids==old['rows'][v+p]['ids']
                rows.append(dict(text=text,ids=enc.ids,name=n,family=item['family'],N=N,R=role,part='object',gold=item['gold'],group=i,frame=2*p+q,old=v,split='new' if i<320 else 'flip' if i<323 else 'control'))
    assert len(rows)==len(set(v['text']for v in rows))==1328
    print(tag,len(rows),max(len(v['ids'])for v in rows),[v['name']for v in rows[1280::4]])
    return dict(model=describe(tag),rows=rows,cols=old['cols'],units=old['units'],target=old['target'])
if __name__=='__main__':
    check_write(R,6<<30)
    assert not (R/'seal.json').exists()
    orig=read(old34/'final.json')['sha256']
    files=[objects,old34/'glm_signed.npz',old34/'glm/scores.npz',src/'p4734_run.py',src/'p4734_panel.py']
    for tag in MODELS:files.extend([old34/f'{tag}.json',old34/tag/'map.npz',old34/tag/'forecast.npz'])
    for path in files[1:]:assert sha(path)==orig[str(path.relative_to(ROOT))]
    pool=select()
    for tag in MODELS:write(R/f'{tag}.json',panel(tag,pool))
    if 'seal'in sys.argv:
        assert read(R/'verified.json')==read(old34/'verified.json')
        for f,h in read(old34/'seal.json').items():
            if f.endswith('.py')or f.endswith('p4733\\qwen.json'):
                assert sha(ROOT/f)==h;files.append(ROOT/f)
        files+=[R/'protocol.md',*R.glob('*.json'),*src.glob('p4735*.py')]
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
