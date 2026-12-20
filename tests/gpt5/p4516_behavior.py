"""Truth is held fixed. Generic and truncated controls are predictions, never additional facts."""
from p4516_data import *
def behavior16(q,log):
    m=layout16();a=m['a'];y=m['y'];z,full,base,alias=ledger16(m);w=winner15(z,q)
    old=w[full];ask=w[alias];both=old[:,:,[1,4]];gen=w[base]
    need(np.array_equal((old==y[:,None,None]).all((1,2)),[r['stable']=='True'for r in readcsv16(V15)]),'old')
    need(int((old==y[:,None,None]).sum())==2560,'full')
    table=[];summary={};log('join',1,5)
    def diff(s):return z[s,10]-z[s,9]
    def row(j,name,tag,sel):
        ref=inv.HUES[y[j]] if j>=0 else ''
        ans=w[sel]
        return dict(code=a[j]['code']if j>=0 else '',taxon=a[j]['taxon']if j>=0 else '',name=name,role=tag,
          reference=ref,answers=names16(ans),hits=int((ans==y[j]).sum()) if ref else '',asks=len(sel),
          yellowMinusWhite=' '.join('%.5f'%x for x in diff(sel)),blueMinusYellow=' '.join('%.5f'%x for x in (z[sel,1]-z[sel,10])))
    for h,x in enumerate(m['alt']):table.append(row(x['j'],x['name'],x['kind'],alias[h]))
    for j,v in enumerate(a):
        for k,key in enumerate(['taxon','common']):
            table.append(row(j,v[key],key,full[j,k]))
            table.append(row(j,m['heads'][j][k],['genus','last'][k],base[j,k]))
    for v in read(D16/'questions.json')+read(D16/'reuse.json'):
        if ['diagnostic',-1] in v['uses'] and v['form']==0:
            name=v['noun'];table.append(row(-1,name,'probe',[m['ids'][name,f]for f in range(5)]))
    log('cases',2,5)
    def profile(x):
        g=defaultdict(set)
        for j in x:g[a[j]['genus']].add(int(y[j]))
        return dict(n=len(x),both=sorted(k for k,v in g.items() if len(v)>1))
    rows=[]
    for label,fn in dict(all=lambda v:True,syn=lambda v:v['kind']=='syn',vern=lambda v:v['kind']=='vern',
        strict=lambda v:a[v['j']]['strict'],disjoint=lambda v:int(v['sharedCommon'])==int(v['sharedTax'])==0,
        sameGenus=lambda v:v['kind']=='syn' and v['sameGenus']=='True',newGenus=lambda v:v['kind']=='syn' and v['sameGenus']=='False').items():
        part=defaultdict(list)
        for h,x in enumerate(m['alt']):
            if fn(x):part[x['j']].append(h)
        def ok(j):return ask[part[j]]==y[j]
        prev=[j for j in part if (old[j]==y[j]).all()]
        wins=[j for j in prev if ok(j).all()]
        result=summary[label]=dict(aliases=sum(map(len,part.values())),subjects=len(part),before=profile(prev),after=profile(wins),
           five=sum(int(s.all(1).sum()) for s in map(ok,part)),hits=sum(int(ok(j).sum())for j in part),
           avg=summarize16(a,part,lambda j:[np.mean(old[j]==y[j]),ok(j).mean(),ok(j).mean()-np.mean(old[j]==y[j])]))
        rows.append(dict(group=label,n=len(part),before=len(prev),after=len(wins),genera=' '.join(profile(wins)['both'])))
    log('answers',3,5)
    comp={}
    for label,sub in [('all',range(len(a))),('strict',[j for j,v in enumerate(a) if v['strict']]),('multi',[j for j,v in enumerate(a) if ' ' in v['common']]),
            ('strictMulti',[j for j,v in enumerate(a) if ' ' in v['common'] and v['strict']])]:
        for k,key in enumerate(['taxon','common']):
            def gain(j):
                x=(both[j,k]==y[j]).astype(float);u=(gen[j,k]==y[j]).astype(float)
                return [x.mean(),u.mean(),(x-u).mean(),(x-u)[0],(x-u)[1],(both[j,k]==gen[j,k]).mean()]
            comp[label+'_'+key]=summarize16(a,sub,gain)
    log('truncation',4,5)
    yn=['Cornelian Cherry Dogwood','Cornelian cherry dogwood','European Cornel']
    targeted=all(x['answers']==' '.join(['yellow']*5) for x in table if x['role']=='probe' and x['name'] in yn)
    need(len([x for x in table if x['role']=='probe' and x['name'] in yn])==3,'targeted')
    check=[t for t in book(A16)['traits'] if t['taxon'] in ['Linum trigynum','Cornus mas']]
    stats=dict(n=len(a),uniqueInputs=len(z),oldHits=int((old==y[:,None,None]).sum()),summary=summary,ablation=comp,
        mas=targeted,extra=check,gate=gate16(read(D16/'questions.json'),np.load(D16/'scores.npy')[:-16]),
        pilot=gate16(read(D16/'pilot.json'),np.load(D16/'pilot.npy'),True))
    return stats,table,rows
if __name__=='__main__':stage16(C16,behavior16,dict(design='Follow frozen field basic and tests. Full-vocab unique tops for the five parent questions and all roster aliases. One observation per species before within-genus averaging. Cluster bootstrap by family. Intervals describe this sample. Truncation is literal last whitespace word, report sensitivity excluding single-word names. Names with usable aliases are a selected subset. Same words across append/case controls not independent.',
    budget='CPU 900s 100 MiB'),[A16,G16],['p4516_data.py','p4516_field.py'])
