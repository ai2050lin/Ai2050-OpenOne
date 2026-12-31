"""Recreate a delayed state twice with the exact same ids. Late B36 is a within-layer causal null."""
from p4794_first import *
def build():
    check_write(R,8<<30);verify(R/'firstlock.json');assert not(R/'latelock.json').exists()
    b=verified('base');y=verified('first');doc=read(R/'panel.json');G=read(R/'groups.json')
    spec=read(R/'first.json');tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    rows=[];seq=[]
    def put(tier,i,context,prior,changed,at,early,record,oldkey=None):
        d=record['detail'];x=record|dict(at=at,tokens=changed)
        x['qualifier']=hit(tk.decode(changed),x['fine'].split())
        srcs=sources(x,b)
        arms={}
        for prefix,k in [('clean','nn'),('hit',early)]:
            now={'keep':'nn','36':'zn','38':'nz','both':'zz','equal':'cc','otherGroup':'xx'}
            for l in srcs:now['restore'+l]=l+l
            for k1,v in now.items():
                label='natural'if k1=='keep'and prefix=='clean'else prefix+k1
                arms[label]=[k,v]
        assert 0<=prior<len(context)+at-1
        rows.append(dict(tier=tier,id=i,prompt=x['prompt'],name=x['name'],form=x['form'],fine=x['fine'],detail=d,at=at,oldkey=oldkey,
            earlier=prior,history=changed[:at],target=changed[at],expected=changed[at:],sources=srcs,arms=arms))
        seq.append(context+changed[:at])
    reasons=[]
    for j,h in enumerate(spec['rows']):
        g={x['arm']:x for x in y if x['seq']==j}
        if g['natural']['tokens']!=h['expected']:continue
        for arm in ['off36','both','off38']:
            r=g[arm];u=h['history']+r['tokens']
            if r['tokens'][0]==h['target']:continue
            a=assess(h|dict(text=tk.decode(u),tokens=u,stop=r['stop']),tk)
            if a['category']in ['specific','quantity']and a['at']>h['at']:
                put('free',h['id'],doc['seq'][h['id']],h['earlier'],u,a['at'],r['now'],h);break
    oldDoc=read(old/'panel.json');oldB=read(old/'base/outputs.json')
    for q in read(old/'test/outputs.json'):
        if q['arm']!='D':continue
        i=q['seq'];x=oldB[i]
        if q['tokens'][x['at']]==x['tokens'][x['at']]:continue
        d=next((h for h in b if h['name']==x['name']),None)
        if not d or d['detail']not in G['38']:continue
        a=assess(q|dict(detail=d['detail'],fine=d['fine']),tk)
        orig=assess(x|dict(detail=d['detail'],fine=d['fine']),tk)
        if a['category']in ['specific','quantity']and a['at']>x['at'] and orig['at']==x['at']:
            ctx=oldDoc['seq'][i]
            put('old',i,ctx,len(ctx)+x['at']-1,q['tokens'],a['at'],'zn',x|dict(detail=d['detail'],fine=d['fine']),'old_'+x['detail'])
    for i in range(0,len(b),4):
        x=b[i];y=b[i+3];base=doc['seq'][i];ctx=doc['seq'][i+3]
        if x['role']!='test'or x['at']!=0 or y['at']<0 or x['detail']not in G['38']:continue
        if ctx[:-1]!=base or tk.decode(ctx[-1:])!=' the':continue
        put('controlled',i,ctx,len(base)-1,y['tokens'],y['at'],'zn',y)
    print('delayed',collections.Counter(x['tier']for x in rows),sum(len(x['arms'])for x in rows))
    print([(x['name'],x['id'],x['tier'],x['arms']['hitkeep'])for x in rows if x['tier']!='controlled'])
    assert rows
    write(R/'late.json',dict(model=describe('glm'),seq=seq,rows=rows))
    write(R/'latelock.json',links([R/'firstlock.json',R/'first/done.json',R/'late.json',R/'groups.json',src/'p4794_late.py',src/'p4794_run.py']))
if __name__=='__main__':build()
