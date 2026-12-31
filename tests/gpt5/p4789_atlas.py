"""Exploratory cross-form native atlas. Mean direction of reference objects never includes the target word."""
from p4789_results import *
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def produce(tag):
    atlas.mkdir(exist_ok=True,parents=True)
    p,doc,tk,d,tr=fetch(tag);G=grid(records(tag));n=doc['model']['blocks']-4
    shared,ctrl=doc['shared'],doc['ctrl']
    keep=tr['keep'].tolist();idx=[keep.index(j)for j in shared];act=[keep.index(j)for j in ctrl]
    down=read_down(tag,keep)
    z=tr['z0'];u=z[2][:,idx];a=z[2][:,act]
    fresh=[r['id']for r in rows if r['group']=='fresh']
    pool=[r['id']for r in rows if r['group']in ['fresh','supply']]
    pairs=[r['id'] for r in rows if r['group']=='poly' and r['id']<r['flip']]
    assert len(pairs)==32
    data={}
    for j in [0,8,14,n]:
        obj,last=tr['h'+str(j)]
        data['noun'+str(j)]=obj;data['last'+str(j)]=last
    for name,x in zip(('gate','up','z'),z):
        data[name]=x[:,idx];data['ctrl_'+name]=x[:,act]
    data['write']=u@down[:,idx].T;data['ctrl_write']=a@down[:,act].T
    def head(i,f):return G[i,f]['raw']['trace']['tokens'][0]
    def pieces(i,f):
        j=i*2+f
        return {doc['seq'][j][l] for l in doc['spans'][j]}
    def has(i):return all(G[i,f]['raw']['status']=='hit' for f in [0,1])
    qual={i:has(i) for i in range(len(rows))}
    rel=[];mean=[];ind=[]
    for name,x in data.items():
        x=x.astype(float)
        if name=='last0':assert np.all(x==x[0])
        mat=x.reshape(len(rows),2,-1)
        # Same words in both readings, matched prompt type. Contrast against independent names in the other form.
        for restrict in ['all','noSameFirst']:
            group=[]
            for i in pairs:
                j=rows[i]['flip'];line=dict(i=i,j=j,name=rows[i]['name'],a=rows[i]['value'],b=rows[j]['value'],
                    qualified=qual[i]and qual[j],where=name,subset=restrict)
                for f in [0,1]:
                    forbid={head(i,f),head(j,f)}
                    pp=[k for k in pool if rows[k]['name']!=rows[i]['name'] and not pieces(k,1-f)&pieces(i,f) and (restrict=='all'or head(k,1-f)not in forbid)]
                    left=[k for k in pp if rows[k]['value']==rows[i]['value']]
                    right=[k for k in pp if rows[k]['value']==rows[j]['value']]
                    line['aN'+str(f)]=len(left);line['bN'+str(f)]=len(right)
                    if not left or not right:line['f'+str(f)]=None;continue
                    v=mat[left,1-f].mean(0)-mat[right,1-f].mean(0)
                    delta=mat[i,f]-mat[j,f]
                    line['f'+str(f)]=float(unit(delta)@unit(v))
                line['cos']=None if line['f0']is None or line['f1']is None else (line['f0']+line['f1'])/2
                if line['cos'] is not None:group.append(line)
                rel.append(line)
            for subset,group1 in [('all',group),('qualified',[v for v in group if v['qualified']])]:
                vals=[y['cos']for y in group1];nn=len(vals);pos=sum(y>1e-7 for y in vals)
                mean.append(dict(stage=name,filter=restrict,subset=subset,n=nn,positive=pos,mean=float(np.mean(vals)) if nn else None))
        # Same-category advantage; equal name token counts and no name token in common.
        xx=mat[fresh];center=unit(xx-xx.mean(0,keepdims=True));similarity=center[:,0]@center[:,1].T
        for control in ['all','length','differentFirst']:
            vals=[]
            for l,i in enumerate(fresh):
                def match(j):
                    if i==j or pieces(i,0)&pieces(j,1):return False
                    if control!='all'and len(doc['spans'][2*i])!=len(doc['spans'][2*j+1]):return False
                    return control!='differentFirst'or head(i,0)!=head(j,1)
                ix=[k for k,j in enumerate(fresh)if match(j)]
                yes=[k for k in ix if rows[i]['value']==rows[fresh[k]]['value']];no=[k for k in ix if k not in yes]
                if yes and no:vals.append(float(similarity[l,yes].mean()-similarity[l,no].mean()))
            ind.append(dict(stage=name,subset=control,n=len(vals),mean=float(np.mean(vals))if vals else None))
    # Exact native units in the measured context before any alteration.
    cells=[];byunit=[]
    for kind,cols in [('shared',idx),('control',act)]:
        for l in cols:
            norms=np.linalg.norm(down[:,l])
            w=z[2,:,l];seq=int(np.argmax(abs(w)))
            byunit.append(dict(layer=n,unit=keep[l],kind=kind,downNorm=norms,peakPrompt=rows[seq//2]['prompts'][seq%2],
                  peakZ=w[seq],peakWrite=norms*abs(w[seq]),positive=int((w>0).sum()),total=len(w),
                  byClass=json.dumps({key:float(w[[i*2 for i in fresh if rows[i]['value']==key]].mean())for key in sorted({rows[i]['value']for i in fresh})})))
            for seq,f in enumerate(w):
                i=seq//2;form=seq%2;raw=G[i,form]['raw']
                cells.append(dict(name=rows[i]['name'],prompt=raw['prompt'],row=i,form=form,layer=n,unit=keep[l],kind=kind,position=raw['position'],
                     siluGate=z[0,seq,l],up=z[1,seq,l],z=f,writeLength=norms*abs(f),raw=raw['top'],runner=raw['rival'],margin=raw['rawMargin']))
    save(atlas/f'{tag}_units.csv',byunit);save(atlas/f'{tag}_cases.csv',cells)
    save(atlas/f'{tag}_pairs.csv',rel);save(atlas/f'{tag}_shift.csv',mean)
    save(atlas/f'{tag}_reuse.csv',ind)
    book=dict(model=tag,layer=n,source=sha(p/'done.json'),phase=4789,shared=shared,control=ctrl,poly=mean,fresh=ind)
    write(atlas/f'{tag}.json',book)
    print(tag,'relative',[(v['stage'],v['n'],v['positive'],round(v['mean'],3))for v in mean if v['filter']=='all'and v['subset']=='all'])
    print('filtered',[(v['stage'],v['n'],v['positive'],round(v['mean']or 0,3))for v in mean if v['filter']=='noSameFirst'and v['subset']=='all'])
    print('reuse',[(v['stage'],v['n'],round(v['mean']or 0,3))for v in ind if v['subset']=='length'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:produce(tag)
