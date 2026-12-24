from p4609_panel import *
import numpy as np
from collections import defaultdict,Counter
from itertools import combinations
B=P/'p4610'
def run():
    check_write(B,2**24);d=B/'common1'
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    rows=read(d/'pool.json')['rows']
    score=np.stack([np.load(d/'qwen.npy'),np.load(d/'glm.npz')['scores']])
    assert np.isfinite(score).all()
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r['obj'],r['slot']].append(i)
    toks=[Tokenizer.from_file(str(folder/'tokenizer.json'))for folder in (Q,G)]
    complete=[];singles=[]
    for (obj,slot),ii in by.items():
        rr=[rows[i]for i in ii];r=rr[0];g=r['gold'];name=list(dict.fromkeys(y['label']for y in rr))
        assert len({y['gold']for y in rr})==1
        meta=dict(obj=obj,slot=slot,group=r['domain'],family=r['family'],gold=g,genus=r.get('genus'),names=name,indices=ii)
        s=score[:,ii]
        m=s[:,:,g]-np.delete(s,g,axis=-1).max(-1)
        meta.update(margins=m.tolist(),first=s.argmax(-1).tolist(),passed=(m>0).all(1).tolist())
        if len(ii)==2:singles.append(meta);continue
        assert len(ii)==4 and len(set((v['form'],v['template'])for v in rr))==4
        if r['domain']=='flower':
            assert len(name)==2
            tokens=[[tok.encode(a,add_special_tokens=False).ids for a in name] for tok in toks]
            meta.update(tokens=tokens,overlap=[sorted(set(x)&set(y))for x,y in tokens])
        else:meta.update(parts=list(dict.fromkeys(y['part']for y in rr)),overlap=[[],[]])
        meta['usable']=all(meta['passed']) and not any(meta['overlap'])
        complete.append(meta)
    good=[v for v in complete if v['usable']]
    same=[];different=[];paired=[]
    for a,b in combinations(good,2):
        if a['group']!=b['group']:continue
        if a['obj']==b['obj']:paired.append([a['obj'],a['gold'],b['gold']]);continue
        if a['group']=='flower' and a['genus']==b['genus']:
            (same if a['gold']==b['gold'] else different).append([a['obj'],b['obj']])
    summary={}
    for kind in ('flower','fruit','food','bird'):
        selected=[v for v in complete if v['group']==kind]
        summary[kind]=dict(n=len(selected),q=sum(v['passed'][0]for v in selected),glm=sum(v['passed'][1]for v in selected),both=sum(all(v['passed'])for v in selected),usable=sum(v['usable']for v in selected))
    cross=[[[v['obj'],v['slot']] for v in good if v['gold']==c] for c in range(11)]
    report=dict(model=['Qwen3-14B','GLM4-9B'],summary=summary,single_names=len(singles),joint=good,parts=paired,same=same,different=different,byColor=cross,pool=sha(d/'pool.json'))
    write(B/'joint.json',report);write(B/'unfiltered.json',dict(all=complete,incomplete=singles))
    print(summary,len(paired),len(same),len(different))
    print([(a['obj'],a['names'][0],a['slot'])for a in good][:30])
if __name__=='__main__':run()
