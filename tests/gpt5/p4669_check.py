"""Independent four-cell arithmetic and evidence checks on factual targets."""
from p4669_eval import *
def color_pairs(scores,kind,mask):
    select=[i for i in np.where(mask)[0]if None not in tasks[i]['truth'][:2]and tasks[i]['truth'][0]!=tasks[i]['truth'][1]]
    labels=np.array([tasks[i]['truth'][:2]for i in select])
    null=next(i for i,v in enumerate(tasks)if v['family']=='null' and v['role']==tasks[select[0]]['role'])
    def details(x):
        pred=x[...,:11].argmax(-1)
        hit=pred==labels[:,None,None,:]
        margins=np.stack([a[...,l[0]]-a[...,l[1]] for a,l in zip(x,labels)])
        slope=margins[...,0]-margins[...,1]
        return dict(n=int(slope.size),both=int(hit.all(-1).sum()),positive=int((slope>0).sum()),
                    mean=float(slope.mean()),both_orders=int((slope>0).all(2).sum()),
                    all_forms=int(hit.all((1,2,3)).sum()))
    return dict(real=details(scores[select]),unknown=details(scores[[null]*len(select)]))
def run(tag):
    path=verify(tag)
    old=read(B/(tag+'_summary.json'))
    diag={}
    rows=read(B/(tag+'.json'))['rows']
    for i in range(0,len(rows),4):
        block=rows[i:i+4]
        assert [(r['order'],r['focus'])for r in block]==[(0,0),(0,1),(1,0),(1,1)]
        assert all(Counter(r['ids'])==Counter(block[0]['ids'])for r in block)
    raw=np.load(path/'scores.npz')
    lookup={q:i for i,q in enumerate(raw['names'].tolist())}
    scores=raw['natural'].reshape(n,2,2,2,-1).astype(float)
    diag['pairs']={k:color_pairs(scores,k,masks[k])for k in ['plant2','food0']}
    def format_gain(x):
        order=x[...,11:13].max(-1)
        season=x[...,13:17].max(-1)
        m=order-season
        return [int(m[...,0].size),int((m[...,0]>m[...,1]).sum()),int(((m[...,0]>0)&(m[...,1]<0)).sum()),float((m[...,0]-m[...,1]).mean())]
    for key in ['plant4','season4']:
        diag[key]=format_gain(scores[masks[key]])
    for k in [20,28,34,39]:
        g=np.load(path/f'gradient{k}.npy').reshape(n,2,2,2,-1)
        # Independent test based on explicit pair differences per order.
        a=(g[:,0,:,0]-g[:,0,:,1]).mean(1)
        b=g[:,1,:,0]-g[:,1,:,1]
        flags=[]
        for i in np.where(plant)[0]:
            direction=a[plant&(family!=family[i])].mean(0)
            flags.append(bool(np.all((b[i]@direction)>0)))
        main=old['at'][str(k)]['raw']['plant2']['paired'][0]
        assert abs(main-np.mean(flags))<1e-7
        no_name=next(i for i,v in enumerate(tasks)if v['family']=='null' and v['role']==2)
        cue=unit(focus(g)[no_name])
        projection=(g*cue[None,:,None,None,:]).sum(-1,keepdims=True)
        projected=g-projection*cue[None,:,None,None,:]
        residual,_=classify(projected)
        template_hits=((b[plant]@cue[1])>0).all(1)
        item=dict(without_axis=residual['plant2']['paired'],by_unknown=ci(template_hits,family[plant]))
        diag[k]=item
        if k==39:continue
        y=raw['b'+str(k)].reshape(len(lookup),n,2,2,2,-1).astype(float)
        original=y[lookup['natural'],plant,:,:,:,:11]
        flipped=y[lookup['swap'],plant,:,:,:,:11]
        def contrasts(v):
            x=(v[:,:,0,0]-v[:,:,0,1]+v[:,:,1,0]-v[:,:,1,1])/2
            return x-x.mean(-1,keepdims=True)
        total=contrasts(original)
        swapped=contrasts(flipped)
        state=.5*(1-project(swapped,total))
        assert abs(state-old['at'][str(k)]['rescue']['plant2']['state'])<1e-7
        item['format']={arm:format_gain(y[lookup[arm],masks['plant4']|masks['season4']])for arm in ['natural','mid','swap','joint','full']}
        item['pairs']={arm:color_pairs(y[lookup[arm]],'plant2',plant)['real']for arm in ['natural','mid','swap','joint','full']}
        item['norm_check']=float(np.max(abs(raw['natural']-raw['b'+str(k)][lookup['full']])))
    curve=old['formation']
    diag['terms']={}
    for lower,upper in [(20,28),(28,34),(34,39)]:
        diag['terms'][lower]=[sum(curve[str(b)][key]for b in range(lower+1,upper+1)) for key in ['attn','mlp']]
    assert abs(sum(sum(v)for v in diag['terms'].values())+old['terminal']-1)<1e-4
    write(B/(tag+'_check.json'),diag)
if __name__=='__main__':
    from collections import Counter
    check_write(B,1<<27)
    for tag in sys.argv[1:]:run(tag)
