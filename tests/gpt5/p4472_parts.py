"""P4472 real role-block group exclusions, factorial downstream unit transfer (organ subset only)."""
from contextlib import ExitStack
import p4472_causal as c
from p4472_causal import (n,LS,np,BASE,read,save,need,file_sha,b,e,h,ps,layout,bf,floats,threadpool_limits,src,
                         execute,check_write,json,parent,digest,validate_plan,make,r,projections)
ROOT=BASE/'parts';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='49a13dc08d03cb1e58769deba363f82250ce5c003f39dfcf8312e152d604205e'
ARMS=['base','P64','omit3274','omit5','omit9','omit11','P1','P8','only5','only9','only11',
      'restore','carry','wrong','wrong_restore']
N=len(ARMS)
RULE=('After seeing weak sufficiency of B5 U3274 but strong P64. Organ only; development, 144 directions. '
 'Frozen P64, remove B5 U3274 or a layer from that intervention, only one layer, top 1/8 per block, '
 'cross P64 with B34 final U9998 (own vs P64-induced value). Control at U9999 by adding or subtracting '
 'the change scaled to equal isolated down-column norm in FP32. Relative realized dose RMS within 5%. '
 'Compare exact endpoints for reused base and P64, exact U transfer and restore. Same first token as causal. '
 'Report full panel separately from family-held Ptest 13 species and two orders. Conditional loss=full minus '
 'restore, isolated effect=carry minus base; interaction=loss minus isolated. Require loss>=.10, '
 'loss vs sham>=.05 with paired bootstrap lower>0, each order for functional dependence. '
 'Isolated sufficient for most effect if carry>=.5*full projection and >=.5*full hits both orders. '
 'U3274 or a block major in P64 if omission costs >=.1 natural and lower>0 both orders. Test P8 compactness '
 'by >=.75 P64 shift and >=.75 P64 hit rate each order. Pointwise 4000 bootstrap seed4472, '
 'exploratory only (<20 species). No claims about necessity on clean prompts. CUDA 11GiB, 9GiB RAM, 2GiB disk 1800s.')
def design():
    q=n.data();ids=[i for i,x in enumerate(q['cases']) if x['panel']=='organ']
    s=dict(arms=ARMS,seed=4440,ref=REF,ids=ids,**r.subsets(q['cases']))
    q['cases']=[q['cases'][i] for i in ids]
    need(ids==list(range(192,336)) and all(len(x['spans']['P'])==1 for x in q['cases']),'aligned organ')
    return make(__file__,'parts','P4472 花果固定名单的逐层扣除与 B34 第 9998 单元双向传递',
        '部位路径的 9998 作用依赖同时改变的其他单元。',
        '移除早层候选，交叉复原和孤立移入末位乘积，匹配下投影剂量。',RULE,q,s,
        ['p4472_rank.py','p4472_causal.py'],layers=list(range(41)),boundary='B5/9/11 part token, B34 final 9998 and adjacent control.')
def prior():
    need(file_sha(c.D/'index.json')==REF,'source')
    b.prior(c);c.prior()
def run(q,s):
    t,old,log=n.runner(D,1800,11)
    rows=q['cases'];size=len(rows)
    zone=t.from_numpy(e.spanmap(rows)).cuda()
    token,slot,mate,starts,counts=layout(n.data()['cases'])
    srcids=starts[np.array(s['ids'])^1]
    need(all(counts[s['ids']]==1),'one token')
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,size,8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            if l%5==0:check_write(D,2**29)
            hs=[];values=[]
            if l in LS:
                idx=t.from_numpy(np.load(r.D/f'rank{l}.npz')['P'][:64]).long().cuda()
                gold=t.from_numpy(np.array(bf(n.D,f'{l}_z')[srcids])).view(t.bfloat16).cuda()
            with net.block(l) as layer:
                if l==34:
                    w=layer.mlp.down_proj.weight[:,9998:10000].float()
                    lengths=w.norm(dim=0)
                    need((lengths>0).all().item(),'norm')
                    np.save(D/'columns.npy',w.cpu().numpy())
                for j,(mask,rot) in enumerate(meta):
                    X=fields[j];cut=slice(8*j,8*j+8);zone0=zone[cut]
                    if l==5:X=[X[0]]*N
                    def early(_,args):
                        x=args[0];a=ARMS[k]
                        if a in ('base','carry','wrong','omit'+str(l)):return
                        if a.startswith('only') and a!='only'+str(l):return
                        use=idx
                        if a=='omit3274' and l==5:use=idx[1:]
                        if a=='P1':use=idx[:1]
                        if a=='P8':use=idx[:8]
                        local=x[zone0];local[:,use]=gold[cut][:,use];x[zone0]=local
                        return (x,)
                    def late(_,args):
                        x=args[0];a=ARMS[k]
                        if a=='restore':x[:,-1,9998]=track[0][:,0]
                        if a=='carry':x[:,-1,9998]=track[1][:,0]
                        if a in ('wrong','wrong_restore'):
                            d=track[1][:,0].float()-track[0][:,0].float()
                            if a=='wrong_restore':d=-d
                            x[:,-1,9999]=x[:,-1,9999].float()+d*(lengths[0]/lengths[1])
                        track.append(x[:,-1,9998:10000].clone())
                        return (x,)
                    track=[]
                    with ExitStack() as hooks:
                        if l in LS:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(early))
                        if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(late))
                        for k,x in enumerate(X):X[k]=old.apply(layer,x,mask,rot)
                    fields[j]=X
                    if l==34:values.append(t.stack(track,1))
                    if l in (5,9,11,33,39):hs.append(t.stack([x[:,-1] for x in X],1))
            if hs:np.save(D/f'last{l+1}.npy',old.bits(t.cat(hs)))
            if values:np.save(D/'units.npy',old.bits(t.cat(values)))
            log('B'+str(l),l+1,41)
        out=t.cat(hs);scores=[]
        for x in out.transpose(0,1):
            a=[]
            for v in x.split(64):
                y=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float()
                vals,ix=y.topk(2,1)
                groups=t.stack([t.logsumexp(y[:,j],1) for j in q['design']['choices']],1)
                a.append(t.cat([groups,ix,vals,t.logsumexp(y,1,keepdim=True)],1))
            scores.append(t.cat(a).cpu().numpy())
        np.save(D/'scores.npy',np.stack(scores,1));log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    ids=s['ids'];rows=q['cases']
    raw=np.load(D/'scores.npy')
    need(np.isfinite(raw).all() and np.array_equal(raw[:,:2,:15],np.load(c.D/'scores.npy')[ids][:,[0,5],:15]),'decisions')
    for l in (6,10,12,34,40):
        old=np.load(c.D/f'last{l}.npy',mmap_mode='r')[ids][:,[0,5]]
        cur=np.load(D/f'last{l}.npy')
        need(np.array_equal(cur[:,:2],old),'hs')
        if l<=34:
            for k,v in [(0,[12,13]),(1,[11,14])]:
                need((cur[:,v]==old[:,k:k+1]).all(),'shared path')
    z=n.f64(np.load(D/'units.npy'))
    need(np.array_equal(z[:,:2,0],n.f64(np.load(c.D/'units.npy'))[ids][:,[0,5]]),'source units')
    need(np.array_equal(z[:,[11,12,13,14],0],z[:,[0,1,0,1],0]) and
         np.array_equal(z[:,[11,12],1],z[:,[1,0],1]),'unit')
    w=np.load(D/'columns.npy').astype(float)
    lens=np.linalg.norm(w,axis=0)
    norm=(z[:,1,0]-z[:,0,0])*lens[0]
    shams=(z[:,[13,1],1]-z[:,[0,14],1])*lens[1]
    Y=np.array([x['gold'] for x in rows]);j=np.arange(len(Y));T=Y[j^1]
    pred=b.color(raw.reshape(-1,16),q).reshape(len(rows),N)
    delta=h.margin(raw,Y,T)
    ref=h.margin(np.stack([raw[:,0],raw[j^1,0]],1),Y,T)[:,1]
    loss=delta[:,1]-delta[:,11];sole=delta[:,12];sham=delta[:,1]-delta[:,14]
    X=np.column_stack([delta,delta[:,1:2]-delta[:,2:6],loss,loss-sole,loss-sham,sole-delta[:,13]])
    labels=ARMS+['cost3274','cost5','cost9','cost11','loss','interaction','loss_control','carry_control']
    groups=r.groups(q,s)
    result={'control_cos':float(w[:,0]@w[:,1]/lens.prod())};tab=[];stats=[]
    paired=np.array([x['pair'] for x in rows])
    for name in ['organ','Pfit','Ptest','PtestNP','PtestPN']:
        mask=groups[name]
        beta,lo,hi=projections(X[mask],ref[mask],paired[mask])
        dose=np.linalg.norm((shams-norm[:,None])[mask],axis=0)/np.linalg.norm(norm[mask])
        need(dose.max()<=.05,'RMS dose')
        g=result[name]=dict(n=int(mask.sum()),species=len(np.unique(paired[mask])),dose=dose.tolist())
        for i,k in enumerate(labels):
            v=g[k]=dict(group=name,arm=k,n=g['n'],species=g['species'],beta=float(beta[i]),
               lo=float(lo[i]),hi=float(hi[i]),hit=None,both=None)
            if i<N:
                yes=pred[:,i]==T
                v.update(hit=int(sum(yes[mask])),both=int(sum(mask[::2]&yes[::2]&yes[1::2])))
            stats.append(v)
    both=[result['Ptest'+o] for o in ['NP','PN']]
    result['conditional']=all(g['loss']['beta']>=.1 and g['loss_control']['beta']>=.05 and
                              g['loss_control']['lo']>0 for g in both)
    result['isolated']=all(g['carry']['beta']>=.5*g['P64']['beta'] and g['carry']['hit']>=.5*g['P64']['hit'] for g in both)
    result['compact']=all(g['P8']['beta']>=.75*g['P64']['beta'] and g['P8']['hit']>=.75*g['P64']['hit'] for g in both)
    result['major']={k:all(g[k]['beta']>=.1 and g[k]['lo']>0 for g in both)
                     for k in ['cost3274','cost5','cost9','cost11']}
    for i,row in enumerate(rows):
        tab.append(dict(case_id=row['case_id'],pair=row['pair'],family=row['family'],order=row['order'],
            first=pred[i].tolist(),natural=float(ref[i]),margin=delta[i].tolist(),z=z[i].tolist()))
    return result,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
