"""Freeze one shared route from discovery objects, before any intervention."""
from p4795_panel import *
def choose(b):
    dat=np.load(R/'base/trace.npz')
    ids=[[i for i,r in enumerate(b)if r['discovery']and r['slot']=='whole'and r['kind']==k and r['form']==j]for k in ('fruit','other')for j in range(3)]
    assert all(ids)
    scores=[]
    for j in range(14,36):
        a=dat[f'head{j}'];avg=np.stack([a[:,ix].mean(1)for ix in ids])
        for h in range(32):
            scores.append(dict(block=j,head=h,read=avg[:,0,h].tolist(),norm=avg[:,1,h].tolist(),score=float(avg[:,1,h].min())))
    order={j:sorted([s for s in scores if s['block']==j],key=lambda s:-s['score'])for j in range(14,36)}
    layer=max(order,key=lambda j:sum(x['score']for x in order[j][:4]))
    ids=[x['head']for x in order[layer][:8]]
    return dict(layer=layer,heads=ids[:4],controls=ids[4:],discovery=[x['seq'] for x in b if x['discovery']and x['slot']=='whole'and x['task']=='color'],scores=scores)
def build():
    verify(R/'seal.json');check_write(R,8<<30)
    b=verified('base');p=read(R/'panel.json');head=choose(b)
    def label(x):return x['colors'][0]if x['at']>=0 else ''
    pools=collections.defaultdict(list);eligible=[]
    for x in b:
        if x['task']=='color'and label(x) in groups:pools[x['entity'],label(x)].append(x)
    for (w,c),u in pools.items():
        if len(u)>=2:eligible.extend(u)
    good={x['seq']for x in eligible}
    def get(h,mode):
        def valid(d):
            if mode=='slot':return d['name']==h['name']and d['entity']!=h['entity']and label(d)!=label(h) and d['slot']!='whole'and d['label']==label(d)
            if d['name']==h['name']or d['slot']!='whole'or d['echo']or d['label']!=label(d):return False
            if mode=='across':return d['kind']!=h['kind']and label(h)==label(d)
            return h['kind']==d['kind']and (label(h)==label(d))==(mode=='same')
        possible=[d for d in eligible if valid(d)]
        if not possible:return -1
        def priority(d):
            y,x=d['seq'],h['seq']
            return (d['form']!=h['form'],len(p['spans'][y])!=len(p['spans'][x]),not d['discovery'],(y*2017+x*431)%4001)
        return min(possible,key=priority)['seq']
    rows=[];prefix=[];spans=[];cases=[]
    for h in b:
        i=h['seq'];hist=h['tokens'][:max(h['at'],0)]
        prefix.append(p['seq'][i]+hist);spans.append(p['spans'][i])
    for h in b:
        i=h['seq']
        probe=h['name']=='apple'and h['slot']=='whole'and h['form']==0 and label(h)=='red'
        if i not in good and not probe:continue
        eq=pools[h['entity'],label(h)]
        if h not in eq[:2]:continue
        fit=h['label']==label(h) and not h['discovery']and not h['echo']and not probe and h['name']not in ('wild strawberry','redcurrant','sweet lemon','blood orange','mandarin orange','blackberry')
        if not fit and h['name']not in ['banana','lemon','apple','orange','cherry','watermelon','pear','strawberry','mango','kiwi','coconut','peach','avocado','lime','tangerine','redcurrant','wild strawberry']:continue
        old=next((x for x in eq if h!=x),dict(seq=-1))
        src={k:get(h,k)for k in ['same','different','across','slot']};src['rephrase']=old['seq']
        kind=h['kind'] if h['slot']=='whole'else 'parts'
        role=kind if fit else 'diagnostic'
        def add(i,kind,arms):
            c=len(cases)
            cases.append(dict(seq=i,scope=kind,first=h==eq[0],entity=h['entity'],label=label(h),src=src,arms=arms,expected=b[i]['tokens'][max(b[i]['at'],0):],parent=h['seq']))
            for a in arms:rows.append(dict(case=c,seq=i,arm=a))
        arms=['natural','cut','match','headBack','zOff','zCtrl','zBack','erase','eraseZ']
        if probe:arms.remove('headBack');arms.remove('zBack')
        if src['different']>=0:arms+=['foreign','foreignCut','foreignZ','zOther']
        if src['same']>=0:arms+=['same','zSame']
        if src['across']>=0:arms+=['across']
        if src['slot']>=0:arms+=['slot','slotCut']
        add(i,role,arms)
        if h==eq[0]and h['slot']=='whole':
            k=(i//4)*4+3;assert b[k]['name']==h['name']
            add(k,'kind_'+role,['natural','cut','match','zOff','zCtrl','erase'])
    print('layer heads',head['layer'],head['heads'],head['controls'])
    print('stable',len(eligible),'branches',len(rows),'scope',collections.Counter(x['scope']for x in cases))
    ref=sorted({x['seq']for x in cases}|{j for x in cases for j in x['src'].values()if j>=0})
    doc=dict(model=p['model'],route=head,cases=cases,rows=rows,seq=prefix,spans=spans,refs=ref)
    return doc
if __name__=='__main__':
    doc=build()
    if 'freeze'in sys.argv:
        assert not(R/'lock.json').exists()
        write(R/'test.json',doc)
        write(R/'lock.json',links([R/'seal.json',R/'base/done.json',R/'test.json',R/'cross.md',src/'p4795_lock.py',src/'p4795_run.py']))
