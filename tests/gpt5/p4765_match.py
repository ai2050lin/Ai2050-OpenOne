from p4765_panel import *
def match(rows,doc,top,prob):
    pools=defaultdict(lambda:[[],[]]);pairs={};seq=doc['seq'];ref=np.array(doc['ref'])
    for i,r in enumerate(rows):
        s=seq[i];task=r['task']
        key=(task,int(top[i]),s[-1],len(s),r.get('frame'),r.get('order'))
        pools[key][int(ref[i]!=top[i])].append(i)
    for task in ['natural','color','word']:
        out=[];used=set();edges=[]
        for key,(a,b)in pools.items():
            if key[0]!=task:continue
            for x in a:
                for y in b:
                    dist=abs(float(prob[x])-float(prob[y]))
                    if dist<=.05:edges.append((dist,x,y))
        for _,x,y in sorted(edges):
            if x in used or y in used:continue
            used.update([x,y]);out.append([x,y])
        pairs[task]=out
    for task in ['word','color']:
        cand=defaultdict(list)
        for i,r in enumerate(rows):
            if r['task']!=task or r['role']not in ('Copy','original'):continue
            j=i+1
            if len(seq[i])!=len(seq[j])or seq[i][-1]!=seq[j][-1]or top[i]!=top[j]:continue
            gap=abs(float(prob[i])-float(prob[j]))
            if gap<=.05:cand[r['family']].append((gap,i,j))
        pairs[task+'Role']=[list(min(v)[1:])for v in cand.values()]
    return dict(pairs=pairs)
def seal():
    assert not (R/'seal.json').exists()
    fs=[*src.glob('p4765*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4764_retry.py',*(ROOT/n for n in read(previous/'seal.json') if n.endswith('.py'))]
    for k in MODELS:
        a,b=[read(f/f'{k}.json')for f in (previous,R)]
        for name in ('target','ctrl','model','selected','control','arms'):assert a[name]==b[name]
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    print(sha(R/'seal.json'))
if __name__=='__main__':seal()
