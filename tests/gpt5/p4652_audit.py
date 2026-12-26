"""Recalculate selection, per-family resampling, direction counts and behavior qualification."""
from p4652_atlas import *
def margin(y,target):
    mask=np.arange(11)==target[:,None]
    return (y*mask).sum(-1)-np.where(mask,-np.inf,y).max(-1)
def sample(m):return [int(m.sum()),int(m.reshape(-1,2).any(1).sum())]
def audit(tag,mode):
    check_write(B,60<<20)
    paired=mode=='pair'
    p=B/(tag[0]+('2' if paired else '1'))
    for name,h in read(p/'done.json').items():assert sha(p/name)==h
    a=read(B/(tag+'.json'));hits,alias,tail,head=masks(a)
    fam=np.array([o['cluster']for o in a])
    assert np.all(fam[pair]==fam) and len(set(fam))==32
    target=np.array([o['target']for o in a]);gold=np.array([o['gold']for o in a])
    c=np.load(p/'cal.npz');r=np.load(p/'eval.npz');assert r['lock']==sha(p/'cal.npz')
    assert r['err'].max()<.002 and c['err']<.002
    q=c['q'];l=margin(q,target)
    pick=np.where((l>=.25).any(1),np.where(l>=.25,l,np.inf).argmin(1),l.argmax(1))
    assert np.array_equal(pick,c['pick'])
    y=r['scores'].astype(float)
    details=dict(errors=[float(c['err']),*r['err'].tolist()],hits=hits.sum(0).tolist())
    if paired:
        stats=c['stats'];details['sharedEnergy']=[ci(.5+.5*d)for d in stats[2:]]
        base=np.load(B/(tag[0]+'1')/'eval.npz')['scores'][0].astype(float)
        base[:,9]=base[pair,1]
        names=['C','D','Cf','Df']
        fixed=c['ds'][c['fixed']]
        orig=np.sqrt((stats[:2]**2).sum(0))
        scales=np.vstack([c['sel'],fixed,fixed])
        assert np.max(abs(base[:,0]-c['base']))<.002
        valid=(l>0).all(0)
        fi=np.where(valid,abs(l-.25).sum(0),np.inf).argmin(0)
        assert np.all(c['fixed'][valid.any(0)]==fi[valid.any(0)])
        j=(np.arange(2)[:,None],pick,I)
        diff=margin(c['qt'],target)
        use=(diff>0)&((l[j]<=0)|(abs(diff-.25)<abs(l[j]-.25)))
        assert np.array_equal(use,c['use'])
        assert np.allclose(np.where(use,c['trial'],c['ds'][pick]),c['sel'])
    else:
        base=y[0];y=y[1:]
        names=['G','GE','GW','T','TE','TW','A','AE','AW']
        orig=np.load(L/(tag[0]+'1')/'plantsteps.npz')['norms'][3,:,2]
        scales=c['scales'].repeat(3,axis=0)
        details['noOverlapMax']=float(abs((y[1::3]-base)[:,~hits]).max())
        assert details['noOverlapMax']<.002
        details['atlasReplay']=float(abs(base[:,[2,6,7,8,9]]-np.load(p/'atlas.npz')['y']).max())
        assert details['atlasReplay']<.002
    Y=base.argmax(-1);initial=Y[:,0]!=target
    ok=(Y[:,[0,1,2,4,5]]==gold[:,None]).all(1)
    allok=ok&ok[pair]
    pred=y.argmax(-1);hit=pred==target[:,None];flips=pred!=Y
    natural=margin(base[:,0],target)
    lead=margin(y[:,:,0],target)
    shift=np.stack([f(x,target)-f(base,target)for x in y])
    eligible=(Y[:,0]==gold)
    clean=tail&((Y[:,6:8]==gold[:,None]).all(1))
    details.update(original=Y[:,0].tolist(),baseGold=(Y==gold[:,None]).sum(0).tolist(),qualify=sample(ok),pairQual=sample(allok),
        initial=sample(initial),tailOK=sample(clean),aliasOK=sample(alias&ok),tailBase=ci(f(base,target)[:,6]-f(base,target)[:,7],tail))
    details['arms']={}
    rows=[]
    for j,n in enumerate(names):
        strict=hit[j,:,:3].all(1)&(~flips[j,:,3:6]).all(1)&ok
        ext=strict&(~flips[j,:,6:9]).all(1)&(~flips[j,:,9] if paired else hit[j,:,9])
        details['arms'][n]=dict(hit=hit[j].sum(0).tolist(),flip=flips[j].sum(0).tolist(),strict=sample(strict),
            new=sample(initial&hit[j,:,0]),fromGold=sample(eligible&hit[j,:,0]),strictBoth=int((strict&strict[pair]).sum()//2),extendedBoth=int((ext&ext[pair]).sum()//2),
            delta=[ci(x)for x in shift[j].T],alias=ci(shift[j,:,2]-shift[j,:,5],alias),tail=ci(shift[j,:,6]-shift[j,:,7],tail),head=ci(shift[j,:,8]-shift[j,:,7],head),
            tailOK=ci(shift[j,:,6]-shift[j,:,7],clean),aliasOK=ci(shift[j,:,2]-shift[j,:,5],alias&ok),scale=ci(scales[j]))
        for i,o in enumerate(a):
            row=dict(i=i,family=o['cluster'],name=o['name'],arm=n,scale=scales[j,i],gold=gold[i],target=target[i],lead=lead[j,i],lead0=natural[i],eligible=int(ok[i]),alias=int(alias[i]),tail=int(tail[i]),head=int(head[i]))
            for k in range(10):row.update({f'base{k}':Y[i,k],f'after{k}':pred[j,i,k],f'delta{k}':shift[j,i,k]})
            rows.append(row)
    sheet(tag+'_'+mode+'.csv',rows)
    details['tests']={}
    for left,right in ([(0,1),(2,3)] if paired else [(0,3),(0,6),(3,6)]):
        lm=lead[[left,right]]
        common=initial&(lm>0).all(0)
        tight=common&(abs(lm[0]-lm[1])<=.5)
        if not paired and left==0 and right==3:
            # Diagnostic of low gains only when both arms miss.
            miss=initial&(lm<=0).all(0)&(abs(lm[0]-lm[1])<=.5)
        else:miss=np.zeros(64,bool)
        for key,v in dict(common=common,tight=tight,qualified=tight&ok,fromGold=tight&eligible,equal=tight&(scales[left]==scales[right]),miss=miss).items():
            rkey=names[left]+'_'+names[right]+'_'+key
            result=dict(n=sample(v),index=I[v].tolist())
            details['tests'][rkey]=result
            if not v.any():continue
            result.update(lead0=ci(natural,v),baseQual=sample(ok&v),aliasN=sample(alias&v),tailN=sample(tail&v),headN=sample(head&v))
            vals=[]
            for i in [left,right]:
                vals.append(dict(norm=orig*scales[i],scale=scales[i],lead=lead[i],teach=shift[i,:,0],rewrite=shift[i,:,1],alias=shift[i,:,2]-shift[i,:,5],leaf=shift[i,:,3],
                       other=shift[i,:,4],otherAbs=abs(shift[i,:,4]),wrongAlias=shift[i,:,5],tail=shift[i,:,6]-shift[i,:,7],head=shift[i,:,8]-shift[i,:,7],r9=shift[i,:,9],r9Abs=abs(shift[i,:,9]),
                       flip=flips[i,:,4].astype(float),flip9=flips[i,:,9].astype(float),keep=1.-flips[i,:,3:6].any(1),aliasHit=hit[i,:,2].astype(float),rewriteHit=hit[i,:,1].astype(float)))
            for k in vals[0]:
                mask=v & dict(alias=alias,tail=tail,head=head).get(k,True)
                u,w=vals[0][k],vals[1][k]
                result[k]=[ci(x,mask) for x in [u,w,w-u]]
            result['rawFlips']=flips[[left,right]][:,v].sum(1).tolist()
            result['rawHits']=hit[[left,right]][:,v].sum(1).tolist()
    write(B/(tag+'_'+mode+'.json'),details)
    print(tag,mode,details['qualify'],details['pairQual'])
    for key,o in details['arms'].items():print(key,o['hit'][0],o['flip'][4],o['strictBoth'],o['alias'],o['tail'])
    for key,o in details['tests'].items():
        if key.endswith(('tight','common','miss')):print(key,o['n'],o.get('other'))
if __name__=='__main__':audit(*sys.argv[1:3])
