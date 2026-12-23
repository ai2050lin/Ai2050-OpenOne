"""Freeze new genera before using any model outputs."""
from p4575_gpu import *
from collections import Counter
R=P/'p4576'
PARENT='9a33ea9c6399f622a222c0d0c3b0ad642cfa19550648e3e006a34a8d4542881e'
PANEL=P/'p4534/pairs/local/panel.npz'
Q=P/'p4531/material/local/questions.json'
FRAMES=['Focus on the flower.\nPlant:\n','Focus on the leaves.\nPlant:\n']
SUF='\nTypical flower color: "'
def panel():
    sub,rr,cases,_,_=material()
    oldgen={v['genus'].split('|')[-1].lower() for v in sub+cases}
    to=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    pre=[to.encode(x).ids for x in FRAMES]; post=to.encode(SUF).ids
    need([len(x) for x in pre]==[7,7] and post==rr[0]['ids'][rr[0]['pos'][6]:],'tpl')
    oldnames={tuple(v['ids'][v['pos'][4]:v['pos'][6]]) for v in rr}
    m=np.load(PANEL);q=jsonread(Q)
    subjects=np.unique(m['pair'][m['scope_same'].astype(bool)|m['scope_primary'].astype(bool)])
    words='black blue brown gray grey green orange pink purple red white yellow violet lavender cream'.split()
    plants=[]
    for i in subjects:
        g=str(m['gen'][i])
        if g.split('|')[-1].lower() in oldgen:continue
        entries=[q[int(m['U'][i,j,0])] for j in range(2)]
        names=[v['ids'][v['start']:v['pos'][0]+1] for v in entries]
        if any(not 2<=len(n)<=11 or tuple(n) in oldnames for n in names):continue
        labels=[to.decode(n)for n in names]
        if any(w in s.lower()for s in labels for w in words):continue
        if any(to.encode(f+s+SUF).ids!=p+n+post for f,p in zip(FRAMES,pre) for n,s in zip(names,labels)):continue
        if not 0<=m['gold'][i]<11:continue
        plants.append(dict(id=entries[0]['code'],genus=g,family=str(m['family'][i]),gold=int(m['gold'][i]),names=labels,token=names))
    cnt=Counter(tuple(n)for a in plants for n in a['token'])
    plants=[a for a in plants if all(cnt[tuple(n)]==1 for n in a['token'])]
    # Match first within genus x hue, then genus. Other cross-plant swaps excluded from semantic estimates.
    pairs=[]
    for key in [('genus','gold'),('genus',),()]:
        group=defaultdict(list)
        for a in plants:group[tuple(a[k]for k in key)].append(a)
        plants=[]
        for v in group.values():
            v.sort(key=lambda a:tuple(map(len,a['token'])))
            while len(v)>1:
                x=v.pop(0)
                def cost(y):
                    return (sum(bool(set(n)&set(k))for n,k in zip(x['token'],y['token'][::-1])),
                       sum(abs(len(n)-len(k))for n,k in zip(x['token'],y['token'])))
                y=min(v,key=cost);v.remove(y);pairs.extend([x,y])
            plants+=v
    rows=[]
    for i,a in enumerate(pairs):
        for u,n in enumerate(a['token']):
            for j,p in enumerate(pre):
                ids=p+n+post
                rows.append(dict(ids=ids,pos=[0]*4+[7,6+len(n),7+len(n),len(ids)-1],subject=i,form=u,frame=j))
    return dict(plants=pairs,rows=rows,frames=FRAMES,suffix=SUF)
if __name__=='__main__':
    check_write(P,6*2**30)
    a=panel();w=a['plants']
    print(len(w),len(set(r['genus']for r in w)),len(set(r['family']for r in w)),sum(r['genus']==w[i^1]['genus']and r['gold']==w[i^1]['gold']for i,r in enumerate(w)),w[:2])
