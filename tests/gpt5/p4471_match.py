"""P4471 matched donor differences, identical injection site and budget, plus single-block MLPs."""
import p4471_audit as a,p4471_early as e
from p4471_early import (np,h,BASE,read,save,file_sha,need,spanmap,make,validate_plan,src,execute,b,parent,threadpool_limits,
                        check_write,f64,ExitStack,csv)
ROOT=BASE/'match';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='87fbfb043e4bf60bafbe765b419984f5df8a68ae3665cd4a08cea084fd2b6615'
ARMS=['base','M','M_HU']+['B'+str(v) for v in range(5,13)]+['addA','addM','permA','permM','rollM']
RULE=('After first branch effects. New same-site dose and single-block MLP test, same 730 exposed directions. '
 'Replace only MLP write at B5..12 singly on aligned role, plus M all eight. Other computations natural. '
 'Restore both H6 and 9998 only at prompt-end in M_HU; compare M_H,M_U,M saved raw. rollM one-position '
 'circular shift of M difference, relative to natural. Independently add donor minus receiver branch difference '
 'to current residual after each corresponding block on same tokens. Within each token/layer scale both directions '
 'to min(normA,normM); deterministic common permutation controls. Same-site additions NOT native branch swaps. '
 'Compare applied BF16 energy after rounding; relative RMS dose mismatch <=5% on each panel and order. '
 'Match natural/M audit all 15 scores, exact native endpoints and all source A/M writes. Signed projection on '
 'natural donor margin. Favor M direction if min effect .10 and M-A >=.05 and M-permM >=.05 with 95% paired '
 'lower bounds >0 both orders, both flower panels. Select one block only by known panel beta. Descriptive test '
 'on new (old aggregate windows exposed): >=20 pairs, both orders >=.10 and CI lower above 0, report difference '
 'vs all other singles. Report H/U joint reset loss, overlap, same-color errors. No inference of editability. '
 'CUDA BF16 8x64 3600s GPU 14GiB host 9GiB disk 4GiB. Seed 4440 model, 4471 paired bootstrap 4000.')
def design():
    q=read(a.RAW/'questions.json');s=dict(arms=ARMS,index=REF,raw=a.INDEX,seed=4440,perm=4471)
    return make(__file__,'match','P4471 同一位置等剂量两支比较、单块 MLP 与 H6 及 9998 联合复原',
       '排除写入大小和注入位置导致的优势。','等强度等位置的物名 MLP 差比注意力差更能改变颜色。',
       '同一位置、同一层、同一对象逐词元等范数并配乱序，比较真实模型答色与同色损伤。',
       RULE,q,s,['p4471_paths.py','p4471_audit.py'])
def prior():
    need(file_sha(a.D/'index.json')==REF and file_sha(a.RAW/'index.json')==a.INDEX,'source')
    b.prior(a);need(src.inventory(a.RAW)==read(a.RAW/'index.json')['files'],'raw')
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    from p4469_cuda import memory
    old.shared=memory;log=loggers(D,3600);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=14*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(D/'runtime.json',rt)
    rows=q['cases'];n=len(rows);rows=rows+rows[:(-n)%8]
    flip=t.arange(8,device='cuda')^1
    zone=t.from_numpy(spanmap(rows)).cuda()
    perm=t.tensor(np.random.default_rng(s['perm']).permutation(5120),device='cuda')
    def write(name,items):np.save(D/(name+'.npy'),old.bits(t.cat(items)[:n]))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            gather={};tests=[];doses=[]
            if l%4==0:check_write(D,2**30)
            if 5<=l<=12:
                idx=0
                previous=[np.load(a.RAW/f'{l}{k}.npy',mmap_mode='r') for k in 'AM']
                anchor=[t.from_numpy(np.array(v)).view(t.bfloat16).cuda() for v in previous]
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    X=fields[j];z=zone[j*8:j*8+8];nat={}
                    if l==5:X=[X[0]]*16
                    def capture(_,args,y):
                        if k==0:nat['A']=y
                    def patch(_,args,y):
                        if k==0:nat['M']=y
                        if k in (1,2,l-2,15):
                            origin=nat['M'];change=origin[flip]
                            if k==15:change=(origin.float()+(change.float()-origin.float()).roll(1,-1)).to(origin.dtype)
                            return t.where(z[:,:,None],change,y)
                    def head(_,args):
                        x=args[0]
                        if k==0:nat['H']=x[:,-1,768:896].clone()
                        if k==2:
                            x=x.clone();x[:,-1,768:896]=nat['H']
                        heads.append(x[:,-1,768:896].clone())
                        return (x,)
                    def unit(_,args):
                        x=args[0]
                        if k==0:nat['U']=x[:,-1,9998].clone()
                        if k==2:
                            x=x.clone();x[:,-1,9998]=nat['U']
                        units.append(x[:,-1,9998].clone())
                        return (x,)
                    heads=[];units=[]
                    with ExitStack() as hooks:
                        if 5<=l<=12:
                            hooks.enter_context(layer.self_attn.o_proj.register_forward_hook(capture))
                            hooks.enter_context(layer.mlp.down_proj.register_forward_hook(patch))
                        if l==28:hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(head))
                        if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                        for k,x in enumerate(X):
                            y=old.apply(layer,x,mask,rot)
                            if 5<=l<=12 and k==0:
                                delta=[]
                                for i,c in enumerate('AM'):
                                    v=nat[c];raw=v[z]
                                    stop=min(len(raw),len(anchor[i])-idx)
                                    tests.append((raw[:stop]==anchor[i][idx:idx+stop]).all())
                                    delta.append(v[flip][z].float()-raw.float())
                                idx+=stop
                                norm=[t.linalg.vector_norm(v,dim=1,keepdim=True) for v in delta]
                                budget=t.minimum(*norm)
                                add=[v*(budget/r.clamp_min(1e-30)) for v,r in zip(delta,norm)]
                                dose=norm+[budget]
                            if 5<=l<=12 and 11<=k<=14:
                                r=add[(k-11)%2]
                                if k>=13:r=r[:,perm]
                                start=y[z].float()
                                y[z]=(start+r).to(y.dtype)
                                dose.append(t.linalg.vector_norm(y[z].float()-start,dim=1,keepdim=True))
                            X[k]=y
                    fields[j]=X
                    if 5<=l<=12:doses.append(t.cat(dose,1)[:stop].clone())
                    if l==28:gather.setdefault('heads',[]).append(t.stack(heads,1))
                    if l==34:gather.setdefault('units',[]).append(t.stack(units,1))
                    if l in [12,27,33,39]:
                        gather.setdefault('last'+str(l+1),[]).append(t.stack([v[:,-1] for v in X],1))
            if 5<=l<=12:
                need(t.stack(tests).all().item() and idx==len(anchor[0]),'branch parity')
                np.save(D/f'dose{l}.npy',t.cat(doses).cpu().numpy())
                del anchor
            for key,parts in gather.items():write(key,parts)
            log('B'+str(l),l+1,41)
        end=t.cat([t.stack([x[:,-1] for x in v],1) for v in fields])[:n]
        del fields
        scores=[]
        for x in end.transpose(0,1):
            out=[]
            for w in x.split(64):
                y=net.logits(t.nn.functional.pad(w,(0,0,0,64-len(w))))[:len(w)].float()
                vals,ix=y.topk(2,1)
                groups=t.stack([t.logsumexp(y[:,c],1) for c in q['design']['choices']],1)
                out.append(t.cat([groups,ix,vals,t.logsumexp(y,1,keepdim=True)],1))
            scores.append(t.cat(out).cpu().numpy())
        np.save(D/'scores.npy',np.stack(scores,1));log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    raw=np.load(D/'scores.npy')
    old=np.load(a.RAW/'scores.npy')
    need(np.array_equal(raw[:,:2,:15],old[:,[0,2],:15]) and np.isfinite(raw).all(),'scores')
    for l in (13,28,34,40):
        prev=np.load(a.RAW/f'last{l}.npy',mmap_mode='r')[:n,[0,2]]
        new=np.load(D/f'last{l}.npy',mmap_mode='r')
        need(np.array_equal(new[:,:2],prev),'end')
        if l<=28:need(np.array_equal(new[:,1],new[:,2]),'split')
    for role in ['heads','units']:
        vals=np.load(D/(role+'.npy'))
        need(np.array_equal(vals[:,2],vals[:,0]),'restored')
    key=lambda k:np.array([x[k] for x in rows])
    gold=key('gold');mate=np.arange(n)^1;other=gold[mate]
    pred=b.color(raw.reshape(-1,16),q).reshape(n,-1)
    v=h.margin(raw,gold,other);d=h.margin(old,gold,other)
    ref=h.margin(np.stack([raw[:,0],raw[mate,0]],1),gold,other)[:,1]
    z=f64(np.load(D/'units.npy'));dz=z-z[:,:1];zref=z[mate,0]-z[:,0]
    train=key('panel')=='known'
    choice=3+int(h.project(v[train,3:11],ref[train]).argmax())
    # Effects removed by restoring H6, U, or both. Positive overlap means subadditivity.
    lh=d[:,2]-d[:,11];lu=d[:,2]-d[:,14];joint=v[:,1]-v[:,2]
    avg=(v[:,3:11].sum(1)-v[:,choice])/7
    X=np.column_stack([v,v[:,12]-v[:,11],v[:,12]-v[:,14],v[:,11]-v[:,13],joint,lh+lu-joint,
        v[:,choice]-avg,v[:,1]-v[:,15]])
    names=ARMS+['M-A','M-perm','A-perm','joint','overlap','vs7','M-roll']
    lookup=np.where(spanmap(rows))[0]
    masses=np.stack([np.load(D/f'dose{l}.npy').astype(float) for l in range(5,13)])
    need(len(lookup)==masses.shape[1] and np.isfinite(masses).all(),'doses')
    summary=dict(selected=ARMS[choice],panels={});stats=[];dose=[];tab=[]
    for panel in ['new','known','organ','same']:
        use=key('panel')==panel
        enough=len(np.unique(key('pair')[use]))>=20
        ok=enough;chosen=enough
        for group in ['all','NP','PN']:
            sub=use if group=='all' else use&(key('order')==group)
            mass=np.sqrt((masses[:,sub[lookup]]**2).sum((0,1)))
            ratios=mass[3:]/mass[2]
            dose.append(dict(panel=panel,group=group,raw_M_over_A=float(mass[1]/mass[0]),
                 A=float(ratios[0]),M=float(ratios[1]),pA=float(ratios[2]),pM=float(ratios[3])))
            compatible=max(abs(ratios-1))<=.05 and abs(ratios[1]/ratios[0]-1)<=.05
            if panel!='same':
                beta,lo,hi=e.projections(X[sub],ref[sub],key('pair')[sub])
                up=h.project(dz[sub],zref[sub])
                if group!='all':
                    ok&=bool(compatible and beta[12]>=.1 and min(beta[16],beta[17])>=.05 and min(lo[16],lo[17])>0)
                    chosen&=bool(beta[choice]>=.1 and lo[choice]>0)
            for j,k in enumerate(names if panel!='same' else ARMS):
                it=dict(panel=panel,group=group,arm=k,n=int(sub.sum()),hit=None,damage=None,beta=None,lo=None,hi=None,unit=None)
                if j<len(ARMS):
                    it.update(hit=int((pred[sub,j]==other[sub]).sum()),damage=int((pred[sub,j]!=gold[sub]).sum()))
                if panel!='same':
                    it.update(beta=float(beta[j]),lo=float(lo[j]),hi=float(hi[j]),unit=float(up[j]) if j<len(ARMS) else None)
                stats.append(it)
        if panel!='same':summary['panels'][panel]=dict(matched=ok,selected=chosen)
    summary['M_match']=all(summary['panels'][p]['matched'] for p in ['new','known'])
    summary['dose']=dose
    for i,r in enumerate(rows):
        tab.append(dict(case_id=r['case_id'],panel=r['panel'],order=r['order'],pair=r['pair'],own=int(gold[i]),other=int(other[i]),
          first=pred[i].tolist(),margin=v[i].tolist(),natural=float(ref[i]),z=z[i].tolist()))
    return summary,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,4)
