"""Freeze receiver and donor assignment using natural trajectories only."""
from p4790_panel import *
H=R/'cross'
def crossdesign(rows):
    q=read(H/'assign.json')
    return [make(i,f,'raw')for i in q['pool']for f in (0,1)]+[y for i in q['receivers']for f in (0,1)for y in
       [make(i,f,'off'),make(i,f,'active'),make(i,f,'restore'),make(i,f,'legacy'),make(i,f,'otherForm',2*i+1-f)]+
       [make(i,f,a,2*j+f)for j in q['donors']for a in ['joint','gate','up']]]
def prepare():
    check_write(H,10<<30);H.mkdir(exist_ok=True);assert not (H/'seal.json').exists()
    p=R/'glm'
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    rows=read(R/'panel.json');doc=read(R/'glm.json')
    nat={r['seq']:r for r in read(p/'outputs.json')if r['arm']=='raw'}
    def item(i,f=0):return nat[2*i+f]
    def top(i):return item(i)['lead'].strip()
    def second(i):return item(i)['rival'][0][0]
    def margin(i):return item(i)['logit'][0]-item(i)['rival'][0][1]
    def span(i):return set(doc['seq'][2*i][j]for j in doc['spans'][2*i])
    def dl(i,j):return abs(len(doc['spans'][2*i])-len(doc['spans'][2*j]))
    def cmp(i,j):
        return (int(second(i)!=second(j)),dl(i,j),int(bool(span(i)&span(j))),abs(margin(i)-margin(j)),i,j)
    def match(A,B,n):
        pairs=[];used=set()
        def key(t):
            i,j=t;c=cmp(i,j)
            return (not(c[:3]==(0,0,0)and c[3]<=.5),not(c[1:3]==(0,0)and c[3]<=.5),c[1],c[2],c[0],*c[3:])
        for i,j in sorted(((i,j)for i in A for j in B),key=key):
            if i in used or j in used:continue
            pairs.append([i,j]);used.update((i,j))
            if len(pairs)>=n:break
        return pairs
    ok=[i for i,r in enumerate(rows)if i>=2 and not r['direct'] and item(i)['stop']!='limit']
    buckets={}
    for i in ok:buckets.setdefault(rows[i]['group']+'/'+top(i),[]).append(i)
    A=buckets.get('ornamental/flower',[]);B=buckets.get('ornamental/plant',[])
    C=[i for i in ok if rows[i]['group']in ('foliage','herb','crop','woody')and top(i)=='plant']
    targets=sorted(A+B,key=lambda i:(second(i)!=doc['labels']['plant' if top(i)=='flower'else 'flower'],margin(i),i))
    rec=[0,1]
    for name,part in [('flower',A),('plant',B)]:
        rec.extend([i for i in targets if i in part][:min(5,max(0,len(part)-10))])
    bc=match([i for i in B if i not in rec],C,9)
    ab=match([i for i in A if i not in rec],[i for i,j in bc]+[i for i in B if i not in rec and i not in dict(bc)][:max(0,9-len(bc))],9)
    for i in targets:
        if len(rec)>=12:break
        if i not in rec and i not in sum(bc+ab,[]):rec.append(i)
    extras=[]
    for a,b,v in [('raptor','waterbird','bird'),('seat','storage','furniture')]:
        extras.extend(match(buckets.get(a+'/'+v,[]),buckets.get(b+'/'+v,[]),2))
    donors=sorted(set(sum(ab+bc+extras,[])))
    assert not set(rec)&set(donors)and len(donors)>0
    q=dict(receivers=rec,donors=donors,pool=sorted(set(rec+donors)),ab=ab,bc=bc,extras=extras,buckets=buckets)
    write(H/'assign.json',q)
    write(H/'panel.json',rows);write(H/'glm.json',doc)
    print('receiver',rec,'donors',donors,'ab',ab,'bc',bc,'extras',extras,len(crossdesign(rows)))
    write(H/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [H/'assign.json',H/'panel.json',H/'glm.json',R/'seal.json',p/'done.json',src/'p4790_run.py',src/'p4790_cross.py',src/'p4790_panel.py']})
if __name__=='__main__':prepare()
