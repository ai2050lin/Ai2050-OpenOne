"""P4602. Paired materials. Immutable Qwen, offline phase."""
from p4585_model import *
import itertools,sys
from collections import defaultdict,Counter
R98=P/'p4598'
D=P/'p4602'
parents={R85:'15eb8bc7ca8657f66b1dd063b1e57540f443615d77aa0addede69c7b4861d94a',R98:'d81002ddfbdb492d3bd28ed92350c17048d45f2024add077f9dc14ea0a4e5388'}
def guard():
    check_write(D,12*2**30)
    for root,h in parents.items():
        check(root/'final.json',h)
        for k,x in jsonread(root/'final.json')['files'].items():check(ROOT/k,x)
def key(s):return hashlib.sha256(('4602/'+s).encode()).hexdigest()
def panel62():
    guard()
    A=jsonread(MAT);B=jsonread(R98/'panel.json')
    R=B['rows'];Z=np.load(R98/'test1/local/effects.npz')['nat40'].astype(float)
    G=np.load(R85/'grad2/local/scores.npy').reshape(96,2,2,3,11)
    ok=(G[:,:,:,:2].argmax(-1)==9).all((1,2,3))
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    enc=lambda s:tok.encode(s).ids
    pairs=[];rows=[];baseline=[]
    def add(group,old,ab,base):
        y=ab[0]['gold'];f=ab[0]['family'];gen=ab[0]['genus']
        need(ab[1]['gold']==y and ab[1]['family']==f and ab[1]['genus']==gen,'same')
        need(ab[0]['id']!=ab[1]['id'] and all(not set(v['token'][0])&set(v['token'][1])for v in ab),'alias')
        pairs.append(dict(group=group,old=old,ab=ab,gold=y,new=1 if y!=1 else 8,family=f,genus=gen))
        baseline.append(base)
        def addrow(u,j,k):
            name=u['names'][j]
            if k==3:text='Field guide.\nSpecies\n'+name+'\nUsual blossom tint: "'
            elif group==85 or k==2:
                m=A['rows'][k];s=m['text'];text=s.replace(A['examples'][0][0]['names'][0],name)
            else:text='Plant catalog.\nSpecies\n'+name+'\n'+B['frames'][k]+': "'
            pre,post=text.rsplit('\n'+name+'\n',1)
            q=enc(pre+'\n');t0=u['token'][j];ids=enc(text)
            need(q+t0+enc('\n'+post)==ids and len(ids)<=36,'token')
            rows.append(dict(id=u['id'],form=j,q=k,ids=ids,text=text,start=len(q),end=len(q)+len(t0)))
        for u in ab:
            for j in range(2):
                for k in range(3):addrow(u,j,k)
        for u in ab:
            for j in range(2):addrow(u,j,3)
    for i in np.flatnonzero(ok):
        add(85,int(i),A['examples'][i],G[i,:,:,:2].tolist())
    idx=defaultdict(dict)
    for i,r in enumerate(R):
        need(r['form']not in idx[r['id']],'duplicate name')
        idx[r['id']][r['form']]=i
    pool=defaultdict(list);count=0
    for code,w in idx.items():
        if len(w)<2:continue
        a,h=w[0],w[1];u,v=R[a],R[h]
        if set(u['token'])&set(v['token']):continue
        count+=1
        if not (Z[:,[a,h]].argmax(-1)==u['gold']).all():continue
        pool[u['family'],u['genus'],u['gold']].append(dict(id=code,names=[u['name'],v['name']],token=[u['token'],v['token']],family=u['family'],genus=u['genus'],gold=u['gold'],idx=[a,h]))
    raw=sum(len(l)*(len(l)-1)//2 for l in pool.values())
    for g in sorted(pool):
        l=sorted(pool[g],key=lambda u:key(u['id']))
        for a,h in zip(l[::2],l[1::2]):
            add(98,-1,[a,h],[Z[:,v['idx']].transpose(1,0,2).tolist()for v in (a,h)])
    need(len({v['id']for pr in pairs for v in pr['ab']})==2*len(pairs),'repeated species')
    need(not {p['family']for p in pairs if p['group']==85}&{p['family']for p in pairs if p['group']==98},'families')
    print('eligible',count,raw)
    for i in [85,98]:
        u=[v for v in pairs if v['group']==i]
        print(i,len(u),len(set(v['family']for v in u)),Counter(v['gold']for v in u))
    return dict(pairs=pairs,rows=rows,width=max(len(r['ids'])for r in rows),eligible=raw,prior=baseline)
def material62():
    z=jsonread(D/'seal.json');check(D/'panel.json',z['panel']);check(D/'protocol.md',z['protocol'])
    check(Path(__file__),z['code'])
    return jsonread(D/'panel.json')
def launch62(tag,fn,**kw):
    doc=material62();check_write(D,12*2**30)
    p=initial82(tag)
    for z in [R85/'grad2',R98/'test1']:
        q=jsonread(z/'offline_plan.json')
        need(q['snapshot']==p['snapshot']and q['choices']==p['choices'],'snapshot')
    p.update(phase=4602,parent=sha(D/'seal.json'),design=dict(n=len(doc['pairs']),material=sha(D/'panel.json'),offline=True,**kw))
    p['environment'].update(weight_change='temporary B19 down low-rank delta, base files immutable')
    for path in Path(__file__).parent.glob('p4602_*.py'):p['code'][path.name]=sha(path)
    b.gpu.__globals__['D']=D;b.gpu(p,fn)
def valid62(tag):
    dr=D/tag/'local';p=jsonread(dr.parent/'offline_plan.json');ix=jsonread(dr/'index.json')
    need(p['phase']==4602 and p['offline']and p['stage']==tag and ix['state']=='completed','stage')
    check(dr.parent/'offline_plan.json',ix['plan']);check(D/'seal.json',p['parent'])
    for k,h in ix['files'].items():check(dr/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return dr
if __name__=='__main__':
    doc=panel62();print('width',doc['width'])
    if sys.argv[-1]=='freeze':
        need(not (D/'panel.json').exists(),'sealed')
        save(D/'panel.json',doc)
        save(D/'seal.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),panel=sha(D/'panel.json'),protocol=sha(D/'protocol.md'),code=sha(Path(__file__)),parents=[*parents.values()]))
