"""Exploratory after the primary forecast lock. No label for a held dose enters the fits."""
from p4709_score import *
def explore(tag):
    rows,A,pref,y,init,sur=load(tag)
    yy=center(A['y']);base=yy[0];d=yy[-1]-base;size=(d*d).sum(-1)
    # One 11-colour axis per recipient. A shared dose curve estimated entirely on OTHER adjective families.
    idx=np.arange(384);fam=np.array([r['fam']for r in rows])
    proj=((yy-base)*d).sum(-1)
    local=sur['local']-base
    axes=((local*d).sum(-1)/size)[...,None]*d
    simple=np.zeros_like(local);split=np.zeros_like(local)
    for f in range(6):
        for k in range(5):
            p=fam!=f;slot=fam==f
            if k<4:p&=(idx//2%4==k);slot&=(idx//2%4==k)
            w=proj[:,p].sum(1)/size[p].sum()
            target=simple if k==4 else split
            # Move only along the observed y11 - y00 axis, fit a scalar directly from the nine anchors.
            for j,(a,b)in enumerate(hold):
                i=int(a>.5);l=int(b>.5)
                h,v=2*a-i,2*b-l
                q=w.reshape(3,3)[i:i+2,l:l+2]
                target[j,slot]=(np.array([1-h,h])@q@np.array([1-v,v]))*d[slot]
    # Treat calibration agreement as an observational stratum. Includes all 384.
    agree=base.argmax(-1)==pref
    low=np.diff(np.sort(base)[:,-2:],axis=1)[:,0]<=1
    distinct=pref!=pref[idx^1]
    strat={}
    for key,s in [('correct',agree),('wrong',~agree),('low',low),('high',~low),('distinct',distinct),
                  ('distinctBoth',distinct&agree&agree[idx^1])]+[(str(i),idx//2%4==i)for i in range(4)]:
        prev=base.argmax(-1)
        available=(pref!=pref[idx^1])&s
        actual=A['y'].argmax(-1)
        item=dict(rows=int(s.sum()),groups=int(s.reshape(48,8).any(1).sum()),
             agree=int(agree[s].sum()),fullFlip=int((actual[-1,s]!=prev[s]).sum()),distinct=int(available.sum()),
             redirect=int((actual[-1,available]==pref[idx^1][available]).sum()),
             fullMargin=float((margins(yy[0],pref)-margins(yy[-1],pref))[available].mean())if available.any()else None)
        for k,u in [('interp',np.min(hold,axis=1)>=0),('extra',np.min(hold,axis=1)<0)]:
            z=y[u][:,s].argmax(-1);q=sur['local'][u][:,s].argmax(-1)
            item[k]=dict(cells=z.size,hits=int((q==z).sum()),flips=int((z!=prev[s]).sum()),
                flipHits=int(((z!=prev[s])&(q==z)).sum()))
        strat[key]=item
    summary={}
    for k,u in [('interp',np.min(hold,axis=1)>=0),('extra',np.min(hold,axis=1)<0)]:
        models={'two':base+simple[u],'fourType':base+split[u],'ownAxis':base+axes[u],
                'local':sur['local'][u],'constant':sur['constant'][u]}
        full=forecast(y[u],models,base)
        # Even an arbitrary real scalar along d cannot account for the perpendicular component.
        delta=center(y[u])-base
        orth=delta-d*((delta*d).sum(-1)/size)[...,None]
        full['lineCeiling']=1-float((orth**2).sum()/(delta**2).sum())
        summary[k]=full
    # Local interaction/curvature: all rows, 11 colours, no preference filtering.
    grid=np.zeros((6,6,384,11))
    for p,z in zip(anchor+hold,np.concatenate([yy,center(y)])):grid[levels.index(p[0]),levels.index(p[1])]=z
    h=np.diff(levels)
    mixed=np.diff(np.diff(grid,axis=0),axis=1)/np.outer(h,h)[:,:,None,None]
    curve=np.sqrt((mixed**2).sum(-1)*.2).reshape(5,5,48,4,2).mean((2,4))
    np.savez(R/f'{tag}_surface.npz',gapMixed=curve,mean=center(grid).mean(2),
        preference=margins(grid,pref)[:,:,distinct].reshape(6,6,-1,4,2).mean((2,4)),
        flip=(grid.argmax(-1)!=base.argmax(-1)).reshape(6,6,48,4,2).mean((2,4)))
    # Pair-specific cue effect on initial 55 gaps. Decompose out the two directions' common level.
    start=A['natural'][576:960]
    def decompose(x):
        x=center(x).reshape(192,2,11)
        return [x.mean(1),(x[:,0]-x[:,1])/2]
    new={}
    for label in ['full0','full8','full14','plain14','last14']:
        vals=[]
        for n,(actual,p)in enumerate(zip(decompose(start),decompose(init[label][:384]))):
            avg=getlabels(tag).mean(0) if n==0 else 0.
            group=lambda m:(m*m).reshape(48,-1).sum(-1)
            den=group(actual-avg)
            vals.append(ci(den-group(actual-p),den))
        new[label]=vals
    out=dict(strata=strat,diagnostics=summary,initialPair=new)
    write(R/f'{tag}_extra.json',out)
    print(tag,'pair',np.round(new['full14'],3))
    for k,dct in summary.items():print(k,[round(dct[c]['R'],4)for c in ['two','fourType','ownAxis','local']],round(dct['lineCeiling'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:explore(tag)
