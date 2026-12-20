"""P4530 CUDA replay of missing last-position modules only. Frozen weights, no patches."""
import hashlib
import p4524_base
from p4530_base import *
NEURONS30=[9998,7339,8362,15391]
def blocks30(l):
    a=panel28(M30);use=a['reuse'];n=len(use);old=use>=0
    x= np.load(D30/f'b{l}.npz');y=np.load(D17/f'b{l}.npz')
    outputs={}
    for k in ('head','mid','z')if l<34 else ('gate','up','z'):
        v=x[k];out=np.empty((n,v.shape[1]),dtype=np.uint16)
        out[~old]=v
        if l<34:out[old]=y[k][use[old]]
        else:out[old]=y[k][use[old]][:,NEURONS30]
        outputs[k]=out
    return outputs,x
def run30(q,m,questions):
    r=m['reuse'];fresh=np.flatnonzero(r<0);anchors=np.flatnonzero(r>=0)[:8]
    idx=np.r_[fresh,anchors];n=len(idx);a=len(fresh)
    batch=[questions[j]for j in idx];batch+=batch[:(-n)%8]
    src=m['origin'][m['used'][idx]]
    t,old,log=gpu_entry(D30,seconds=1800)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        need(net.H==40 and net.width==5120 and net.cfg.intermediate_size==17408,'model')
        weight=t.as_tensor(panel28(S29)['answer34_W'],dtype=t.float32,device='cuda')
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        for j in range(0,len(batch),8):
            rows=[dict(u,ids=u['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(u['ids'])))for u in batch[j:j+8]]
            x,mask,rot,k=old.inputs(net,rows);hs.append(x);pos.append(k)
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'mask')
        verify=[]
        for l in range(36):
            check_write(D30,2*2**30)
            sel=t.cat([h[ii[:,None],p]for h,p in zip(hs,pos)])[:n]
            expected=fetch30(src,l)
            need(np.array_equal(old.bits(sel),expected),'boundary '+str(l))
            verify.append(digest([l,hashlib.sha256(expected.tobytes()).hexdigest()]))
            if l==35:break
            with net.block(l)as layer:
                hooks=[];items=defaultdict(list)
                def before(tag):
                    def savein(module,x):items[tag].append(x[0][ii,last].contiguous())
                    return savein
                def after(tag):
                    def saveout(module,x,y):items[tag].append(y[ii,last].contiguous())
                    return saveout
                ml=layer.mlp;att=layer.self_attn
                if 27<=l<34:
                    hooks=[att.o_proj.register_forward_pre_hook(before('head')),layer.post_attention_layernorm.register_forward_pre_hook(before('mid')),ml.down_proj.register_forward_pre_hook(before('z'))]
                if l==34:
                    hooks=[ml.down_proj.register_forward_pre_hook(before('z')),ml.gate_proj.register_forward_hook(after('gate')),ml.up_proj.register_forward_hook(after('up'))]
                try:
                    for j,h in enumerate(hs):
                        last=pos[j][:,-1]
                        hs[j]=old.apply(layer,h,mask,rot)
                finally:
                    for hook in hooks:hook.remove()
                if l>=27:
                    prev=np.load(D17/f'b{l}.npz');fields={}
                    if l==34:
                        need(t.equal(ml.act_fn(t.cat(items['gate']))*t.cat(items['up']),t.cat(items['z'])),'gate')
                    for k,v in items.items():
                        bits=old.bits(t.cat(v)[:n])
                        need(np.array_equal(bits[a:],prev[k][r[anchors]]),'anchors '+str(l)+k)
                        fields[k]=bits[:a]if l<34 else bits[:a,NEURONS30]
                    if l<34:
                        fields['O']=(weight@att.o_proj.weight.float()).cpu().numpy()
                        fields['D']=(weight@ml.down_proj.weight.float()).cpu().numpy()
                    np.savez(D30/f'b{l}.npz',**fields)
            log('B'+str(l),l+1,36)
        save(D30/'replay.json',dict(inputs=idx.tolist(),anchors=anchors.tolist(),matched=verify))
        log('done',36,36)
def review30(q,m):
    r=m['reuse'];rt=read(D30/'runtime.json');v=read(D30/'replay.json')
    need(rt['offline'] and rt['plan']==file_sha(C30/'offline_plan.json')and rt['runtime']==b.runtime_identity(),'runtime')
    idx=np.array(v['inputs']);n=int((r<0).sum())
    need(len(idx)==n+8 and np.array_equal(idx[:n],np.flatnonzero(r<0))and len(v['matched'])==36,'replay')
    for l in range(36):
        expected=fetch30(m['origin'][m['used'][idx]],l)
        need(v['matched'][l]==digest([l,hashlib.sha256(expected.tobytes()).hexdigest()]),'identity')
    for l in range(27,35):
        rec,p=blocks30(l)
        need(all(np.isfinite(B17(x)).all()and len(x)==len(r)for x in rec.values()),'finite')
        if l<34:need(p['O'].shape==(164,5120)and p['D'].shape==(164,17408)and rec['z'].shape==(len(r),17408),'native')
        else:need(rec['z'].shape==(len(r),4),'units')
    return dict(rows=len(r),reused=len(r)-n,added=n,anchors=8,matchedBoundaries=36,positions=4,neurons=NEURONS30,
        limit='Qwen3-14B CUDA missing module observation and bitwise anchors only, no new text, no edited output. B34 is downstream of hs34 and is not an incoming cause of its state.')
def main30():
    act=sys.argv[1];need(act in ('plan','local','verify'),'mode')
    print(parent.now(),act,'preflight',flush=True)
    q=prior30();m=panel28(M30);docs=read(M30/'local/questions.json')
    need(len(docs)==786 and (m['reuse']<0).sum()==541,'roster')
    extra=dict(capture=SPEC30['capture'],anchors=8,matched=36,questions=digest(docs),
       addition='One downstream check only: retain B34 outputs of native gate,up,z for 9998,7339,8362,15391 after matching all head/mid/product anchor arrays of B27..33. Require hs35 too. Excludes unembedding, no score collection or new behavior claims.')
    plan=plan30(q,__file__,extra,[M30],['p4517_native.py','p4508_local.py','p4440_order.py','p4469_cuda.py'])
    files15(D17,['questions.json']+[f'b{l}.npz'for l in range(27,35)])
    print(parent.now(),digest(plan),len(docs),'541+8',flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(C30,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                run30(q,m,docs);save(d/'conclusion.json',review30(q,m));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(C30/'offline_plan.json')==plan and book(C30)==review30(q,m),'verify')
    print(parent.now(),check30(C30),book(C30),flush=True)
if __name__=='__main__':main30()
