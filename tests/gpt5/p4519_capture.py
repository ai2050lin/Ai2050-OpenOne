"""Record only absent attention arguments. Prefix inference as P4517, including batch order."""
from p4519_base import *
def capture19(q,m,p,h):
    t,old,log=gpu_entry(D19);n=len(p);ids=np.array([r['j']for r in p]);batch=p+p[:(-n)%8]
    last=np.array([v['pos'][-1]for v in p])
    span=int(last.max()+1);index=h.ravel()
    need(len(index)==2464 and span<=64,'extent')
    np.save(D19/'primary.npy',index)
    for j,root in enumerate([DG,OD,RD,D16]):
        files15(root,[f'hs{i}.npy'for i in range(36)])
        log('hash input',j+1,4)
    files15(D17,['b34.npz'])
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        need(net.G==5 and net.H==40 and net.width==5120,'model')
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        for start in range(0,len(batch),8):
            rows=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in batch[start:start+8]]
            x,mask,rot,ix=old.inputs(net,rows)
            hs.append(x);pos.append(ix)
        log('ready',1,37)
        for l in range(36):
            check_write(D19,4*2**30)
            recorded=t.cat([x[ii[:,None],y]for x,y in zip(hs,pos)])[:n]
            need(np.array_equal(old.bits(recorded),reference17(m,ids,l)),'native hs%d'%l)
            if l==35:break
            with net.block(l) as layer:
                if l>=29:
                    ends=[];queries=[];keys=[];values=[]
                    def collect(mod,x):ends.append(old.bits(x[0][ii,tail]))
                    hook=layer.self_attn.o_proj.register_forward_pre_hook(collect)
                try:
                    for z,x in enumerate(hs):
                        if l>=29:
                            tail=pos[z][:,-1]
                            Q,K,V=net.qkv(layer,x,rot)
                            if l==29:
                                need(t.equal(K[:,10],K[:,14]) and t.equal(V[:,10],V[:,14]),'GQA')
                                queries.append(old.bits(Q.transpose(1,2)[ii,tail][:,10:15]))
                                keys.append(old.bits(K[:,10,:span]))
                                values.append(old.bits(V[:,10,:span]))
                            else:
                                keys.append(old.bits(K[:,::5,:span]))
                                values.append(old.bits(V[:,::5,:span]))
                            del Q,K,V
                        hs[z]=old.apply(layer,x,mask,rot)
                finally:
                    if l>=29:hook.remove()
                if l>=29:
                    with np.load(D17/('b%d.npz'%l))as ar:
                        need(np.array_equal(np.concatenate(ends)[:n],ar['head']),'pre-O')
                    if l==29:
                        np.savez(D19/'gqa.npz',q=np.concatenate(queries)[:n],k=np.concatenate(keys)[:n],v=np.concatenate(values)[:n],last=last)
                        scaling=float(layer.self_attn.scaling)
                    else:
                        for name,a in [('k',keys),('v',values)]:
                            data=np.concatenate(a)[index]
                            need(data.shape==(len(index),8,span,128),'prefix')
                            np.save(D19/f'{name}{l}.npy',data)
                            del data
                        del a
                    del keys,values,queries,ends
            log('B%d'%l,l+2,37)
    save(D19/'conclusion.json',dict(count=n,primary=len(index),span=span,scaling=scaling,boundaries=36,preO=[29,30,31,32,33,34],kv='B29 grouped H10-14; B30-34 all 8 KV groups for 2464 primary rows, causal mask applied on replay.'))
    log('complete',37,37)
def main19():
    action=sys.argv[1];need(action in ['plan','local','verify'],'action')
    q=prior19();m,p,h,tr,te=addresses19()
    plan=plan19(q,__file__,dict(common=SPEC19,inputs=digest(p),h=digest(h.tolist()),acquire='Only QK after RoPE and V necessary for token contributions and downstream Jacobian. No old field has prefix K/V. Same approved P4517 material and behavior gates. Replay BF16 block by block through B34 only. All hs0..35 four original positions and each pre-O 29..34 must match bitwise. All 3956 prompt ends on B29, only 2464 primary on B30..34.'),extra=['p4508_local.py','p4440_order.py','p4517_native.py','p4469_cuda.py'])
    print(parent.now(),digest(plan),len(p),flush=True)
    if action=='plan':return
    if action=='local':
        with GpuLease():
            d,ix=begin16(G19,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                capture19(q,m,p,h);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G19/'offline_plan.json')==plan and np.array_equal(np.load(D19/'primary.npy'),h.ravel()),'identity')
    need(read(D19/'runtime.json')['runtime']==b.runtime_identity(),'runtime')
    print(parent.now(),check19(G19))
if __name__=='__main__':main19()
