"""Material-only strict matched controls, no model response selection."""
from p4582_stats import *
from p4582_panel import PREF, POST, HUES, Counter, defaultdict
R83=P/'p4583'
PRE82='169f609996c7226cdb05a9adb1a6ad13dcc646d85622af893736166533bbfa8e'
PA=R83/'panel.json'
def panel():
    check_write(P,14*2**30);check(R82/'final.json',PRE82)
    R83.mkdir(exist_ok=True)
    pp=P/'p4534/pairs/local/panel.npz'
    check(pp,'c6d0cfe99b81f1d717312d49f69451db3a58d78f664f0229f59ffa43a063eed1')
    qp=P/'p4531/material/local/questions.json'
    m=np.load(pp);q=jsonread(qp)
    tr={x['id'] for x in jsonread(T80.parent/'offline_plan.json')['design']['bank']['plants']}
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    enc=lambda s:tok.encode(s).ids
    group=defaultdict(list)
    counts=Counter(str(a).lower() for n in m['names']for a in n)
    for i,ab in enumerate(m['names']):
        names=ab.tolist();family=str(m['family'][i])
        if family in ('Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae') or m['cue'][i]:continue
        if any(not a.isascii()or counts[a.lower()]!=1 for a in names):continue
        if any(h in ' '.join(names).lower() for h in HUES+['violet','grey','cream','scarlet','lavender','gold','crimson','silver']):continue
        ids=[enc(a)for a in names]
        if not all(2<=len(n)<=11 for n in ids) or set(ids[0])&set(ids[1]):continue
        if not all(enc(f+a+POST[0])==enc(f)+t+enc(POST[0])for a,t in zip(names,ids)for f in PREF):continue
        code=q[m['U'][i,0,0]]['code']
        need(all(q[z]['name']==names[k] and q[z]['code']==code for k in range(2)for z in m['U'][i,k]),'identity')
        key=(str(m['gen'][i]),int(m['gold'][i]))
        group[key].append(dict(id=code,names=names,token=ids,genus=key[0],gold=key[1],family=family,train=code in tr,index=i))
    plants=[]
    for key,g in sorted(group.items()):
        edges=[]
        for i,a in enumerate(g):
            for k,c in enumerate(g[:i]):
                if any(set(x)&set(y)for x,y in zip(a['token'],c['token'][::-1])):continue
                gap=[abs(len(x)-len(y)) for x,y in zip(a['token'],c['token'])]
                if min(gap)==0:edges.append((max(gap)>0,max(gap),i,k))
        used=set()
        for _,_,i,k in sorted(edges):
            if {i,k}&used:continue
            plants.extend([g[i],g[k]]);used.update([i,k])
    out=[]
    for i,z in enumerate(plants):
        for u,t in enumerate(z['token']):
            for f,prefix in enumerate(PREF):
                ids=enc(prefix)+t+enc(POST[0]);a=len(enc(prefix));e=a+len(t)
                need(e+7==len(ids) and a==len(enc(PREF[0])),'alignment')
                out.append(dict(ids=ids,pos=[0]*4+[a,e-1,e,e+6],plant=i,form=u,frame=f))
    need(len(set(z['id']for z in plants))==len(plants),'dup')
    print(len(plants),len(out),len(set(z['family'] for z in plants)),sum(not z['train']for z in plants))
    for u in [0,1]:
        sel=[a for i,a in enumerate(plants) if len(a['token'][1-u])==len(plants[i^1]['token'][1-u])]
        print(u,len(sel),len(set(z['family']for z in sel)))
    save(PA,dict(plants=plants,rows=out,prefix=PREF,suffix=POST[0],panel=sha(pp),questions=sha(qp),tokenizer=sha(b.MODEL/'tokenizer.json')))
if __name__=='__main__':panel()
