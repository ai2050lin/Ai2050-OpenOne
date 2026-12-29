"""Paired contrasts on held-out words. Margins and full-vocabulary KL use distinct endpoints."""
from p4753_panel import *
def ci(x):
    x=np.asarray(x,dtype=float).reshape(-1)
    if not len(x):return None
    assert np.isfinite(x).all()
    return [float(x.mean()),*np.quantile(np.random.default_rng(4753).choice(x,(2000,len(x))).mean(1),[.025,.975]).tolist()]
def score(tag,sink):
    d=R/tag;doc=read(R/(tag+'.json'));rows=read(R/'rows.json')
    f=np.load(d/'output.npz');b=np.load(d/'base.npz')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    K=f['kl'].astype(float)
    assert K.shape==(len(ARMS),N) and np.isfinite(K).all() and K.min()>-.0001
    margins=[];length=[];natural=[];flip=[]
    for i,r in enumerate(rows):
        out,j=(f,i)if i<N else(b,i-N)
        tops=out['tokens'][:,j,0]
        def decode(t):return tok.decode([int(t)],skip_special_tokens=False)
        data=dict(model=tag,row=i,prompt=r['text'],arms=ARMS if i<N else ARMS[:1],first=[decode(t)for t in tops],kl=out['kl'][:,j].tolist())
        if r['task']==4:
            a=r['candidates'];y=out['logits'][:,j][:,[doc['words'].index(x)for x in a]].astype(float)
            m=(y[:,0]-y[:,1])*(1-2*r['target'])
            data.update(candidates=a,target=a[r['target']],scores=y.tolist(),margin=m.tolist())
            length.append(len(doc['rows'][i]['N']))
            natural.append(m[0])
            if i<N:
                margins.append(m);flip.append(decode(tops[0]).strip()==a[r['target']])
        sink.write(json.dumps(data,ensure_ascii=False)+'\n')
    # (true, foilA, foilB, placeholder, omit) x word x (family,order) x sense
    z=np.array(natural).reshape(5,64,4,2)
    length=np.array(length).reshape(z.shape)
    ok=(z>0).all(-1)
    tall=np.stack(margins,0).reshape(64,4,2,-1)
    assert np.all(tall[:,:,:,0]==z[0])
    good=ok[0]&~ok[4]
    def summary(index):
        y=z[:,index];o=ok[:,index]
        avg=y.mean(-1)
        return dict(n=int(o.shape[1]*4),both=o.sum((1,2)).tolist(),one=(y>0).sum((1,2,3)).tolist(),
          margin=avg.mean((1,2)).tolist(),qualified=int(good[index].sum()),strict=int((good[index]&~o[1:4].any(0)).sum()),
          stable=int(good[index].all(1).sum()),full=int(o[0].all(1).sum()),correctFree=int(np.array(flip).reshape(64,4,2)[index].sum()),
          contrast=[ci((avg[0]-v).mean(-1))for v in [avg[1:3].mean(0),avg[3],avg[4]]],
          order=[ci((avg[0]-avg[1:3].mean(0))[:,h::2].mean(-1))for h in (0,1)],
          traps=[int((~o[0]&o[i]).sum())for i in range(1,5)])
    eq=(length[:4,:48]==length[0,:48]).all((0,2,3))
    sel=np.flatnonzero(eq)
    details=[]
    for i in range(64):
        details.append(dict(word=rows[C+8*i]['w'],both=ok[:,i].sum(1).tolist(),qualified=good[i].tolist(),
          ownMinusFoil=float((z[0,i]-z[1:3,i].mean(0)).mean()),marginByArm=tall[i].mean((0,1)).tolist()))
    def contrasts(k):
        # Units are classes or words, respectively. No averaging across structures.
        out={k0:ci(k[:,a]-k[:,b]) for k0,a,b in [
           ('shared',5,8),('unique',6,9),('SminusU',5,6),('bothMinusRestore',7,12),('wrongMinusRestore',13,12),
           ('restoreS',7,10),('restoreU',7,11),('jointVsCtrl',3,4),('routeFix',3,15),('routeSpecific',16,15),('nameVsCue',1,2)]}
        out['kl']=k.mean(0).tolist()
        out['pass']=[k for k in ['shared','unique'] if out[k][1]>0]+[k for k,u,v in [('rescue','bothMinusRestore','wrongMinusRestore'),('routeRescue','routeFix','routeSpecific')]if min(out[u][1],out[v][1])>0]
        return out
    core=K[:,:C].T.reshape(32,4,4,-1).mean(1)
    tables={key:contrasts(v)for key,v in zip(tasks[:4],core.transpose(1,0,2))}
    tables['all']=contrasts(core.mean(1));tables['sense']=contrasts(K[:,C:C+384].T.reshape(48,8,-1).mean(1))
    u=tall[:48].mean((1,2))
    cost={k:ci(u[:,a]-u[:,b])for k,a,b in [('name',0,1),('cue',0,2),('joint',0,3),('jointVsCtrl',4,3),
        ('S',8,5),('U',9,6),('gain',12,7),('specific',12,13),('upstreamGain',15,3),('upstreamSpecific',15,16)]}
    cost['interaction']=ci(u[:,0]-u[:,1]-u[:,2]+u[:,3])
    cost['onlyQualified']=tall[:48][good[:48]].mean((0,1)).tolist() if good[:48].any() else None
    cost['both']=(tall[:48]>0).all(2).sum((0,1)).tolist()
    cost['all']=u.mean(0).tolist()
    # Additional exposure sensitivity check (not used to select words or groups).
    prior={r['name'] for r in read(old/'rows.json')}
    fresh=[i for i in sel if rows[C+8*i]['w'] not in prior]
    order=[]
    for h in range(2):
        val=tall[:48,h::2].mean((1,2))
        order.append(dict(name=ci(val[:,0]-val[:,1]),cue=ci(val[:,0]-val[:,2]),
            diff=ci(val[:,2]-val[:,1]),joint=ci(val[:,0]-val[:,3])))
    return dict(new=summary(slice(48)),old=summary(slice(48,64)),matched=summary(sel)if len(sel)else None,kl=tables,loss=cost,words=details,
                posthocClean=summary(fresh) if fresh else None,byOrder=order)
if __name__=='__main__':
    tags=sys.argv[1:] or list(MODELS)
    with (R/('case_results.jsonl' if len(tags)==3 else 'partial.jsonl')).open('w',encoding='utf8')as out:
        for tag in tags:
            a=score(tag,out);write(R/(tag+'_effects.json'),a)
            print(tag,a['new'],[a['kl'][k]['pass']for k in tasks+['all']],flush=True)
