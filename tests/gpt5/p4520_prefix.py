"""Recover only missing name-prefix states and B29 projections after each attention addition."""
from p4520_base import *
def prefixrun20(q,m,p,addr,orig):
    t,old,log=gpu_entry(D20);W,eps=weight20(q)
    n=len(p);batch=p+p[:(-n)%8]
    ids=np.array([v['j']for v in p])
    for i,d in enumerate([DG,OD,RD,D16]):
        files15(d,[f'hs{l}.npy'for l in range(30)]);log('hash input',i+1,4)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        occupied=[];where=[];ordered=[]
        for j in range(0,len(batch),8):
            rows=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in batch[j:j+8]]
            x,mask,rot,ix=old.inputs(net,rows)
            hs.append(x);pos.append(ix)
            a,c=np.where(addr[j:j+8]>=0);where.extend(addr[j+a,c])
            occupied.append((t.tensor(a,device='cuda'),t.tensor(c,device='cuda')))
        need(np.array_equal(where,addr[addr>=0]),'order')
        order=t.tensor(np.unique(where,return_index=True)[1],device='cuda')
        back=t.tensor(where,device='cuda',dtype=t.long)
        W=t.as_tensor(W,dtype=t.float32,device='cuda')
        def ordered20(x):
            v=x[order]
            need(len(v)==13000 and t.equal(x,v[back]),'shared prefix')
            return v
        def project20(x):return (x.float()@W.T).cpu().numpy()
        log('ready',1,32)
        mids=[];raw=[]
        for l in range(30):
            check_write(D20,4*2**30)
            h=t.cat([x[ii[:,None],ix]for x,ix in zip(hs,pos)])[:n]
            need(np.array_equal(old.bits(h),reference17(m,ids,l)),f'anchor {l}')
            unique=ordered20(t.cat([x[s]for x,s in zip(hs,occupied)]))
            need(t.equal(unique[:n],h[:,0]),'prior rows')
            np.save(D20/f'hs{l}.npy',old.bits(unique[n:]))
            raw.append(project20(unique))
            if l==29:break
            with net.block(l) as layer:
                tmp=[]
                def post(module,x):tmp.append(x[0][occupied[z]])
                hook=layer.post_attention_layernorm.register_forward_pre_hook(post)
                try:
                    for z,x in enumerate(hs):hs[z]=old.apply(layer,x,mask,rot)
                finally:hook.remove()
                mids.append(project20(ordered20(t.cat(tmp))))
            log('B%d'%l,l+2,32)
        np.savez(D20/'projections.npz',mid=np.stack(mids),raw=np.stack(raw))
    save(D20/'conclusion.json',dict(old=n,new=len(orig),length=13000,exactPositions=4,boundaries=30,mid=29,eps=eps))
    log('complete',32,32)
def main20():
    action=sys.argv[1];need(action in ['plan','local','verify'],'act')
    q=prior20();m,p,h,tr,te=addresses19();addr,orig=prefix20(p)
    need(book(E20)['gate'] and np.array_equal(orig,np.load(E20/'local/panel.npz')['orig']),'gate')
    plan=plan20(q,__file__,dict(common=SPEC20,inputs=digest(p),addresses=digest(orig.tolist()),rule='End-only fails predeclared 90% gate. Replay identical BF16 prompt order and compare all old positions exactly plus all repeated name prefixes. Unique missing positions only from hs0..29, raw projections before/after attention, float32 no TF32. Do not re-run B29 attention.'),[E20],['p4508_local.py','p4440_order.py','p4517_native.py','p4469_cuda.py'])
    print(parent.now(),digest(plan),len(orig),flush=True)
    if action=='plan':return
    if action=='local':
        with GpuLease():
            d,ix=begin16(G20,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                prefixrun20(q,m,p,addr,orig);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G20/'offline_plan.json')==plan and read(D20/'runtime.json')['runtime']==b.runtime_identity(),'identity')
    print(parent.now(),check20(G20))
if __name__=='__main__':main20()
