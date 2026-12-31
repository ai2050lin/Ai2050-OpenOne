from p4798_panel import *
def teams():
    d=read(previous/'test.json');b=read(previous/'base/outputs.json')
    used={}; ans={}
    for r in d['pairs']:
        i=r['slot']
        if r['food']or r['echo']or b[i]['at']!=0 or b[i+1]['at']!=0:continue
        used.setdefault(r['root'],i)
    I=np.array(list(used.values()))
    for j in (36,38):
        z=np.load(previous/f'base/nodes{j}.npz')['z'].astype(float)
        delta=z[I]-z[I+1];rms=np.sqrt(((z[I]**2+z[I+1]**2)/2).mean(0))
        effect=delta.mean(0);score=abs(effect)/(rms+.01)*np.sqrt(rms)
        sel=np.argsort(-score)[:16];ctrl=[]
        for k in sel:
            ok=(score<score[sel[-1]]*.5)
            ok[ctrl]=False
            ctrl.append(int(np.argmin(np.where(ok,abs(rms-rms[k]),np.inf))))
        ans[str(j)]=dict(sel=sel.tolist(),ctrl=ctrl,effect=effect[sel].tolist(),rms=rms[sel].tolist(),matched=rms[ctrl].tolist())
    return dict(ids=used,groups=ans)
def valid(r):
    return r['at']==0 and r['colors']==[r['label']]and r['state']=='single' and not re.search(r'ish[- ]|[果瓜]|\b(?:or|and|to)\b',r['text'],re.I)
def build():
    panel=read(R/'panel.json');b=verified('base');assert len(panel['seq'])==len(b)
    yes=[];used=collections.Counter()
    for i in range(0,len(b),2):
        x,y=b[i:i+2];l,r=panel['seq'][i:i+2];span=panel['spans'][i]
        if not(valid(x)and valid(y)and len(l)==len(r)and span==panel['spans'][i+1]and l[:span[-1]+1]==r[:span[-1]+1]):continue
        yes.append(i)
    def key(i):
        x=b[i];return (x['label']==b[i+1]['label'],x['food'],x['seenFamily'],x['old'],not x['fresh'],x['form'],i)
    hits=sorted(yes,key=key);pairs=[]
    for same,cap in [(False,90),(True,20)]:
        for turn in range(2):
            for i in hits:
                x=b[i];w=x['entity']
                if i in pairs or used[w]!=turn or (x['label']==b[i+1]['label'])!=same:continue
                if sum((b[u]['label']==b[u+1]['label'])==same for u in pairs)>=cap:break
                pairs.append(i);used[w]+=1
    groups=teams()
    doc=dict(seq=panel['seq'],spans=panel['spans'],model=panel['model'],pairs=pairs,eligible=yes,**groups)
    print(len(yes),len(pairs),len(used),len(groups['ids']))
    print([(i,b[i]['name'],b[i]['form'],b[i]['text'].strip(),b[i+1]['text'].strip())for i in pairs[:35]])
    if 'lock'in sys.argv:
        assert not (R/'lock.json').exists()
        write(R/'test.json',doc);write(R/'lock.json',links([R/f for f in ('seal.json','test.json','base/done.json','cross.md')]+[src/'p4798_route.py']))
if __name__=='__main__':build()
