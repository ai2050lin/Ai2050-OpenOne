"""Cluster by botanical family. Keep raw scores, match by donor length within each direction."""
from p4583_panel import *
CA=R83/'cause1/local'
def holm(d):
    adj=0.
    for i,(key,r)in enumerate(sorted(d.items(),key=lambda a:a[1]['p'])):
        adj=max(adj,min(1,(len(d)-i)*r['p']))
        r['holm']=adj
        r['ok']=bool(r['families']>=10 and r['ci'][0]>0 and r['value']>=.01 and adj<.05)
def grouped(family):
    import types
    return types.FunctionType(ratio.__code__,dict(ratio.__globals__,fam=family),argdefs=ratio.__defaults__)
def auditca():
    ix=jsonread(CA/'index.json');need(ix['state']=='completed','status')
    for f,h in ix['files'].items():check(CA/f,h)
    p=jsonread(PA);pl=p['plants'];n=len(pl)
    need(sha(PA)==jsonread(CA.parent/'offline_plan.json')['design']['material'],'panel')
    raw=np.load(CA/'score.npy').astype(float)
    need(raw.shape==(n*4,11,11)and np.array_equal(raw[:,0],raw[:,-1]),'scores')
    a=center(raw)
    e=((a-a[:,9:10])**2).sum(-1).reshape(n,2,2,11)
    pred=raw.argmax(-1).reshape(n,2,2,11)
    gold=np.array([z['gold']for z in pl])
    hit=pred==gold[:,None,None,None]
    family=np.array([z['family']for z in pl])
    group=grouped(family)
    length=np.array([list(map(len,z['token']))for z in pl])
    other=np.arange(n)^1
    ok=(length==length[other])[:,::-1]
    unseen=np.array([not z['train']for z in pl])
    for i,z in enumerate(pl):
        y=pl[i^1]
        need((z['genus'],z['gold'],z['family'])==(y['genus'],y['gold'],y['family'])and y['id']!=z['id'],'pair')
        for k in range(2):
            need(not set(z['token'][k])&set(y['token'][1-k]+z['token'][1-k]),'overlap')
    out={};primary={}
    def calc(label,mask):
        sel=mask.any((1,2))
        arr=(e*mask[...,None]).sum((1,2))
        den=arr[:,0]
        m={name:group(den-arr[:,i],den,sel)for i,name in enumerate(ARMS82)}
        for lab,i,k in [('alias-wrong',2,3),('norm',4,5),('single',7,8)]:
            m[lab]=group(arr[:,k]-arr[:,i],den,sel,True)
        m.update(questions=int(mask.sum()),hit=hit[mask].sum(0).tolist(),changed=(pred[mask]!=pred[mask][:,:1]).sum(0).tolist(),
        baseline=int(np.bincount(np.broadcast_to(gold[:,None,None],mask.shape)[mask]).max()))
        m['accuracyGap']=group(((hit[...,2]*1-hit[...,3])*mask).sum((1,2)),mask.sum((1,2)),sel)
        out[label]=m
        return m
    strict=np.repeat(ok[:,:,None],2,axis=2)
    for u in range(2):
        for f in range(2):
            mask=np.zeros_like(strict);mask[:,u,f]=ok[:,u]
            lab=f'{u}{f}'
            primary[lab]=calc(lab,mask)['alias-wrong']
    holm(primary)
    calc('strict',strict)
    calc('both',strict&ok.all(1)[:,None,None])
    calc('untrainedPair',strict&(unseen&unseen[other])[:,None,None])
    for f in range(2):calc('focus'+str(f),strict&(np.arange(2)==f))
    # same prompts, attention context changed by one cue
    d=e[...,3]-e[...,2]
    z=(d*strict).sum(1)
    den=(e[...,0]*strict).sum(1)
    gap=z[:,0]/den[:,0].sum()-z[:,1]/den[:,1].sum()
    ctx=group(gap*n,np.ones(n),np.ones(n,bool))
    verdict=all(r['ok']and out[k]['norm']['value']>0 and out[k]['own']['value']>0 and out[k]['hit'][2]>=out[k]['hit'][3]for k,r in primary.items())
    save(R83/'causal.json',dict(tests=primary,results=out,passed=verdict,contextFixedDenominator=ctx))
    with (R83/'pairs.csv').open('w',encoding='utf8',newline='')as fh:
        w=csv.writer(fh);w.writerow(['id','other','name','alias','wrong','focus','gold','E','own','aliasTop','wrongTop','F','squaredErrorGap','Eerror'])
        for i,u,f in zip(*np.nonzero(strict)):
            w.writerow([pl[i]['id'],pl[i^1]['id'],pl[i]['names'][u],pl[i]['names'][1-u],pl[i^1]['names'][1-u],f,HUES[gold[i]],*[HUES[v]for v in pred[i,u,f,[0,1,2,3,9]]],d[i,u,f],e[i,u,f,0]])
    for k,m in out.items():print(k,m['questions'],m['hit'],[round(m[q]['value'],5)for q in ('own','alias','wrong','norm','single')],m['alias-wrong'])
if __name__=='__main__':auditca()
