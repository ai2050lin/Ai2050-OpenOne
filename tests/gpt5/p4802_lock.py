from p4802_panel import *
def correct(x,l):
    return x['stop']!='limit' and x['text'].strip().rstrip('.!?').strip().casefold()==l.casefold()
def planning():
    verify(R/'seal.json')
    d=read(R/'panel.json');b=out('base');n=len(b)
    disc=[i for i,x in enumerate(b)if x['source']!='new']
    ok=[i for i,x in enumerate(b)if correct(x,x['label'])and x['lead'].strip().lower()==x['word']]
    # Direct write decomposition tested on transferred fruit material.
    with np.load(R/'base/trace.npz')as f:
        for k in ('att','mlp'):
            scale={str(j):float(np.linalg.norm(f[k+str(j)][disc].std(0)))for j in range(29,36)}
            d[k]=int(max(scale,key=scale.get));d[k+'Strength']=scale
    d['discovery']=disc;d['eligible']=ok
    # P4801 only for controls and frozen forward signs
    units=d['units']
    with np.load(prev81/'base/native.npz')as f:
        z=f['z'][:149].astype(float);w=f['unitW'].reshape(11,5,-1).mean(1)
        center=w-w.mean(0);feat=np.log(np.stack([z.std(0),np.sqrt((z*z).mean(0)),np.linalg.norm(center,axis=0)],1)+1e-10)
        used=set(units);control=[]
        for a in cdist(feat[units],feat):
            a[list(used)]=np.inf;ix=int(a.argmin());used.add(ix);control.append(ix)
        d['controls']=control;d['direct']=(center[:,units]*z[:,units].mean(0)).tolist()
    token=lambda i:b[i]['tokens'][0]
    length=lambda i:len(d['seq'][i])
    gap=lambda i:margin(b[i])
    kind=lambda i:b[i]['kind']
    name=lambda i:b[i]['name']
    col=lambda i:b[i]['word']
    pool={k:[i for i in ok if kind(i)==k]for k in ('color','name','category')}
    def score(i,j):return abs(gap(i)-gap(j))+.12*abs(length(i)-length(j))
    def alt(i,p):return min(p,key=lambda j:(score(i,j),j),default=-1)
    candidates=sorted((score(i,j),i,j)for i in pool['color']if i not in disc for j in pool['name']if token(i)==token(j))
    independent=[];used=set()
    for cost,i,j in candidates:
        if name(i)in used or name(j)in used:continue
        independent.append([i,j]);used.update([name(i),name(j)])
    primary=[[i,j]for i,j in independent if abs(gap(i)-gap(j))<=1 and abs(length(i)-length(j))<=4]
    rec=list(itertools.chain.from_iterable(independent))
    # Fixed one answer per object and task. Prefer cross-domain token overlap.
    for k in ('category','name','color'):
        for w in sorted(set(name(j)for j in pool[k])):
            if any(name(i)==w and kind(i)==k for i in rec):continue
            wish=[j for j in pool[k]if name(j)==w]
            def cost(i):
                if k=='name':return (not any(token(i)==token(j)for j in pool['color']),gap(i),i)
                return (not any(token(i)==token(j)for j in pool['name']),abs(gap(i)-1.),i)
            rec.append(min(wish,key=cost))
    cases=[]
    for i in rec:
        a=b[i];mine=pool[kind(i)];xpool=pool['name'if kind(i)=='color'else'color']
        same=alt(i,[j for j in mine if name(i)!=name(j) and token(i)==token(j) and b[j]['cat']!=a['cat']])
        cross=alt(i,[j for j in xpool if token(i)==token(j)])
        wrong=alt(i,[j for j in mine if col(j)!=col(i) and name(i)!=name(j) and a['lead'].startswith(' ')==b[j]['lead'].startswith(' ') and a['lead'].strip().istitle()==b[j]['lead'].strip().istitle()])
        form=alt(i,[j for j in mine if i!=j and name(i)==name(j)and a['label']==b[j]['label']])
        cases.append(dict(seq=i,same=same,cross=cross,wrong=wrong,otherForm=form))
    d.update(receivers=cases,pairs=independent,primary=primary)
    return d
if __name__=='__main__':
    d=planning()
    print('discovery',len(d['discovery']),d['att'],d['mlp'],d['controls'])
    for key in ['eligible','receivers','pairs','primary']:print(key,len(d[key]))
    for k in ('same','cross','wrong','otherForm'):print(k,sum(r[k]>=0 for r in d['receivers']))
    if 'lock'in sys.argv:
        assert not (R/'lock.json').exists()
        write(R/'test.json',d)
        write(R/'lock.json',links([R/'test.json',R/'seal.json',R/'base/done.json',src/'p4802_lock.py',src/'p4802_run.py',R/'cross.md']))
