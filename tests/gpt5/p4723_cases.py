"""Link externally established facts and counterexamples to the crossed intervention scores."""
from p4723_score import *
def compute(tag):
    d=R/tag
    D=describe(tag)['blocks']
    v=np.load(d/'natural.npz')['base']
    rows=read(R/f'{tag}.json')['rows']
    assert len(rows)==len(v)
    out=collections.defaultdict(list)
    for i,r in enumerate(rows):
        j=r['i'];b=r['a'];lo,hi=ranges[b]
        if r['form']=='name' and j>=m and b==1:
            x=pairs[j]['pair'][r['j']]
            if x['gold'][b]==['red']:
                out[x['n']].append([r['text'],vocab[lo+int(np.argmax(v[i,lo:hi]))],float(v[i,8]-v[i,4])])
    z=np.load(d/'gain.npy').astype(float)
    ex=[];effect=[]
    ab=[np.load(d/f'ab{k}.npy').astype(float)for k in [D-4,D-1]]
    within=[]
    for b in range(4):
        lo,hi=ranges[b]
        for i,p in enumerate(pairs[:m]):
            truth=[item['gold'][b]for item in p['pair']]
            if not all(truth):continue
            distinct=not bool(set(truth[0])&set(truth[1]))
            candidates=[[vocab.index(a)for a in g]for g in truth]
            def margin(x):
                # both answers consistently ordered as first minus second
                score=x[:,i,:,:,b]
                return np.logaddexp.reduce(score[...,candidates[0]],-1)-np.logaddexp.reduce(score[...,candidates[1]],-1)
            def intact(x):
                return np.stack([np.isin(x[:,i,side,:,b,lo:hi].argmax(-1)+lo,g)for side,g in enumerate(candidates)],axis=1)
            if distinct:
                growth=[margin(q)for q in ab]
                effect.append(dict(i=i,q=b,first=p['pair'][0]['n'],second=p['pair'][1]['n'],gold=truth,
                    natural=margin(z)[0].tolist(),selected=[w[[7,3,5,6,9,8,10]].tolist()for w in growth]))
            for layer,w in enumerate(ab):
                correct=intact(w)
                for f in range(2):
                    within.append([i,b,int(distinct),[D-4,D-1][layer],f,*correct[:,:,f].sum(1).tolist()])
    write(d/'cases.json',dict(exceptions=out,discriminating=effect))
    with (d/'answers.csv').open('w',newline='')as h:
        c=csv.writer(h);c.writerow(['i','attr','different','block','format',*range(11)]);c.writerows(within)
    print(tag,out)
    print('first pair',effect[0]['natural'])
    for layer in [0,1]:
        print('joint effects by attribute',D-4 if layer==0 else D-1)
        for b in range(4):
            arr=np.array([w['selected'][layer]for w in effect if w['q']==b])
            if not len(arr):continue
            dif=arr[:,:,0]-arr[:,:,1]
            print(b,len(arr),dif.mean((0,2)).round(3))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:compute(tag)
