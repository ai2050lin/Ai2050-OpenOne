from p4801_panel import *
from scipy.spatial.distance import cdist
def select(d,b,f):
    ok={i for i,x in enumerate(b) if i>=d['train']and eligible(x) and x['tokens'][0] in d['codes'][colors.index(x['label'])]}
    pair=lambda i:i+1 if b[i]['slot']=='skin'else i-1
    both={i for i in ok if pair(i)in ok and len(d['seq'][i])==len(d['seq'][pair(i)]) and d['spans'][i]==d['spans'][pair(i)]}
    oldb=stage_rows('base')+checked('base')
    fam={x['family']for x in oldb};stable={(x['name'],x['slot'],x['label'])for x in oldb if eligible(x)}
    def steady(i):
        a=b[i]
        return (a['name'],a['slot'],a['label'])in stable or any(a['name']==b[j]['name']and a['slot']==b[j]['slot']and a['label']==b[j]['label']and i!=j for j in ok)
    verified={i for i in ok if steady(i)}
    rng=random.Random(4801);records=[];full=f['final'].reshape(-1,11,5).max(-1);order=np.argsort(-full,axis=1)
    for i in sorted(both):
        a=b[i];o=b[pair(i)];L=len(d['seq'][i]);exclude={a['label'],o['label'],*[colors[j]for j in order[i,:2]]}
        runner=a['rival'][0][0];exclude.update(parse(TokenizerCache.decode([runner]),'')[0])
        # No reliance on query answer tokens in the prior input.
        available=[k for k in ok if b[k]['family']!=a['family']and b[k]['entity']!=a['entity']and b[k]['name']!=a['name'] and b[k]['form']==a['form']and b[k]['slot']==a['slot'] and b[k]['kind']=='fruit']
        def cost(j):
            x=b[j];return (int(d['spans'][j]!=d['spans'][i]or len(d['seq'][j])!=L),int(x['excluded']),int(style(x)!=style(a)),int(j not in verified),abs(margin(x)-margin(a)),j)
        pool=sorted(available,key=cost)
        same=[k for k in pool if b[k]['label']==a['label']]
        same.sort(key=lambda k:(cost(k)[0],not(k in both and b[pair(k)]['label']!=o['label']),cost(k)))
        other=[k for k in pool if b[k]['label']not in exclude and b[k]['tokens'][0]!=runner]
        best=None
        for m,n in itertools.combinations(other,2):
            if b[m]['family']==b[n]['family'] or b[m]['label']==b[n]['label']:continue
            h=next((z for z in same if b[z]['family']not in (b[m]['family'],b[n]['family'])),None)
            if h is None:continue
            cm,cn,ch=map(cost,[m,n,h]);score=(cm[0]+cn[0],ch[0],cm[1]+cn[1]+ch[1],cm[2]+cn[2]+ch[2],cm[3]+cn[3]+ch[3],cm[4]+cn[4]+ch[4]+abs(margin(b[m])-margin(b[n])))
            val=score,m,n,h
            if best is None or val<best:best=val
        if best is None:continue
        score,x,y,h=best
        if rng.random()<.5:x,y=y,x
        top,second=map(int,order[i,:2]);assert colors[top]==a['label']
        exact=sum(score[:2])==0;steady2=i in verified and pair(i)in verified
        strict=exact and steady2 and sum(score[2:5])==0 and max(abs(margin(b[k])-margin(a))for k in (x,y,h))<=1
        cat='control'if a['kind']=='control'else 'legacy'if a['excluded']else 'same'if o['label']==a['label']else 'fruit'
        r=dict(seq=i,name=a['name'],slot=a['slot'],form=a['form'],family=a['family'],entity=a['entity'],category=cat,A=x,B=y,S=h,top=top,second=second,rivalID=runner,winner=a['label'],rival=colors[second],opposite=o['label'],ca=b[x]['label'],cb=b[y]['label'],exact=exact,steady=steady2,strict=strict,new=a['family']not in fam,eligibleS=h in both and b[pair(h)]['label']!=o['label'],gap=margin(a),colorGap=float(full[i,top]-full[i,second]),cost=score[-1])
        for k in 'AB':
            l=colors.index(b[r[k]]['label']);delta=float(full[i,top]-full[i,l])
            r['rank'+k]=1+int(np.argmax(order[i]==l));r['deficit'+k]=delta
            r['forecast'+k]='donor'if delta<.4 else 'second'if margin(a)<.4 else 'hold'
        records.append(r)
    chosen=[]
    for cat,cap in [('fruit',120),('same',32),('control',24),('legacy',35)]:
        rows=sorted([x for x in records if x['category']==cat],key=lambda x:(not x['new'],not x['strict'],not x['exact'],not x['steady'],x['cost'],x['seq']))
        used=set();cs=[]
        for keys in (['family'],['entity'],['entity','slot'],['name','slot']):
            taken={tuple(t[k]for k in keys)for t in cs}
            for r in rows:
                key=tuple(r[k]for k in keys)
                if key in taken or r['seq']in used or len(cs)>=cap:continue
                used.add(r['seq']);taken.add(key);cs.append(r)
        chosen+=cs
    return dict(eligible=sorted(ok),paired=sorted(both),pool=records,receivers=chosen)
TokenizerCache=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))

def groups(d,pick):
    with np.load(R/'base/native.npz') as f:
        z=f['z'][:d['train']].astype(float);proj=f['unitW'].reshape(11,5,-1).mean(1).astype(float)
    mu=z.mean(0);std=z.std(0);rms=np.sqrt((z*z).mean(0));center=proj-proj.mean(0)
    score=mu*center
    shared=[9884]+[int(j) for j in np.argsort(-abs(mu)*rms/(std+1e-8)) if j!=9884][:7]
    pos=[[int(j) for j in np.argsort(-a)if j not in shared][:8]for a in score]
    neg=[[int(j) for j in np.argsort(a)if j not in shared][:16]for a in score]
    feat=np.log(np.stack([std,rms,np.linalg.norm(center,axis=0)],1)+1e-9)
    cache={}
    for r in pick['receivers']:
        y,k=r['top'],r['second'];key=f'{y}_{k}'
        if key not in cache:
            p=pos[y];n=[j for j in neg[k] if j not in p][:8]
            use=p+n+shared;skip=set(use);ctrl=[]
            for a in cdist(feat[use],feat):
                a[list(skip)]=np.inf;j=int(a.argmin());ctrl.append(j);skip.add(j)
            cache[key]=[p,n,shared,ctrl[:8],ctrl[8:16],ctrl[16:]]
        r['teams']=cache[key]
    return dict(shared=shared,pos=pos,neg=neg,sets=cache)
def build():
    verify(R/'seal.json')
    d=read(R/'panel.json');b=outputs('base')
    with np.load(R/'base/trace.npz') as f:pick=select(d,b,f)
    d['dictionary']=groups(d,pick);d.update(pick);return d
if __name__=='__main__':
    d=build()
    print([len(d[k])for k in ('eligible','paired','pool','receivers')])
    for cat in ('fruit','same','control','legacy'):
        a=[x for x in d['receivers']if x['category']==cat]
        print(cat,len(a),sum(x['exact']for x in a),sum(x['strict']and x['new']for x in a))
    print(d['dictionary']['shared'])
    if 'lock'in sys.argv:
        assert not(R/'lock.json').exists()
        write(R/'test.json',d)
        write(R/'lock.json',links([R/'seal.json',R/'test.json',R/'base/done.json',src/'p4801_lock.py',src/'p4801_run.py',R/'cross.md']))
