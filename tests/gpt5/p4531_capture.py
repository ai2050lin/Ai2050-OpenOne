"""Missing full-span states and native gates. Original forward, streamed blocks."""
import hashlib
import p4524_base
from p4531_base import *
STATES31=(0,12,20)
GATES31=(20,33)
HEADS31=(28,30)
def offsets31(docs):
    return np.cumsum([0]+[r['pos'][0]-r['start']+1 for r in docs])
def run31(q,m,docs):
    t,old,log=gpu_entry(D31,seconds=2700)
    origin=m['origin'];n=len(docs);anchors=panel28(M30)['used']
    offsets=offsets31(docs);steps=[]
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        need(net.H==40 and net.width==5120 and net.cfg.intermediate_size==17408,'model')
        hs=[];pos=[];ii=t.arange(8,device='cuda');span=[]
        for j in range(0,n,8):
            rows=[dict(u,ids=u['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(u['ids'])))for u in docs[j:j+8]]
            x,mask,rot,k=old.inputs(net,rows);hs.append(x);pos.append(k)
            span.append(t.tensor([i*64+p for i,v in enumerate(rows)for p in range(v['start'],v['pos'][0]+1)],device='cuda'))
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'mask')
        log('input',1,36)
        for l in range(35):
            check_write(D31,2*2**30)
            actual=hashlib.sha256()
            for j in range(0,len(hs),64):
                sel=t.cat([h[ii[:,None],p]for h,p in zip(hs[j:j+64],pos[j:j+64])])
                a=old.bits(sel);actual.update(a.tobytes())
            expected=fetch30(origin,l)
            need(actual.hexdigest()==hashlib.sha256(expected.tobytes()).hexdigest(),'boundary '+str(l))
            steps.append(actual.hexdigest())
            if l in STATES31:
                out=np.lib.format.open_memmap(D31/f'span{l}.npy',mode='w+',dtype=np.uint16,shape=(offsets[-1],5120))
                for j in range(0,len(hs),32):
                    y=t.cat([h.flatten(0,1)[a]for h,a in zip(hs[j:j+32],span[j:j+32])])
                    out[offsets[j*8]:offsets[min(n,(j+32)*8)]]=old.bits(y)
                need(np.array_equal(out[offsets[1:]-1],expected[:,0]),'name')
                out.flush();del out,y
            del expected,sel
            if l==34:break
            with net.block(l)as layer:
                hooks=[];items={};ml=layer.mlp
                def attach(mod,k,width,pre=False):
                    items[k]=np.lib.format.open_memmap(D31/f'b{l}_{k}.npy',mode='w+',dtype=np.uint16,shape=(n,width))
                    def f(module,x,y=None):buffer[k].append((x[0]if pre else y)[ii,last].contiguous())
                    hooks.append(mod.register_forward_pre_hook(f)if pre else mod.register_forward_hook(f))
                if l in GATES31:
                    attach(ml.gate_proj,'gate',17408);attach(ml.up_proj,'up',17408);attach(ml.down_proj,'z',17408,True)
                if l in HEADS31:attach(layer.self_attn.o_proj,'head',5120,True)
                try:
                    for j in range(0,len(hs),64):
                        end=min(j+64,len(hs));buffer=defaultdict(list)
                        for k in range(j,end):
                            last=pos[k][:,-1];hs[k]=old.apply(layer,hs[k],mask,rot)
                        if l in GATES31:
                            need(t.equal(ml.act_fn(t.cat(buffer['gate']))*t.cat(buffer['up']),t.cat(buffer['z'])),'product')
                        for key,a in items.items():a[j*8:end*8]=old.bits(t.cat(buffer[key]))
                        buffer.clear()
                finally:
                    for hook in hooks:hook.remove()
                for v in items.values():v.flush()
                if l in (28,30,33):
                    k='z'if l==33 else 'head'
                    need(np.array_equal(items[k][anchors],blocks30(l)[0][k]),'overlap')
                items.clear()
            log('B'+str(l),l+2,36)
        save(D31/'replay.json',dict(states=steps,anchors=len(anchors),count=n))
        log('done',36,36)
def arr31(key):return np.load(D31/(key+'.npy'),mmap_mode='r')
def review31(q,m,docs,deep):
    r=read(D31/'replay.json');rt=read(D31/'runtime.json')
    need(rt['offline']and rt['runtime']==b.runtime_identity()and rt['plan']==file_sha(N31/'offline_plan.json'),'identity')
    need(len(r['states'])==35 and r['count']==8208 and r['anchors']==786,'field')
    ori=m['origin'];anchors=panel28(M30)['used'];offsets=offsets31(docs)
    for l,h in enumerate(r['states']):
        if deep or l in STATES31:
            ref=fetch30(ori,l)
            need(hashlib.sha256(ref.tobytes()).hexdigest()==h,'old states')
            if l in STATES31:need(np.array_equal(arr31(f'span{l}')[offsets[1:]-1],ref[:,0]),'span')
    for l in HEADS31+GATES31:
        for k in (['head']if l in HEADS31 else ['gate','up','z']):
            x=arr31(f'b{l}_{k}')
            need(x.shape==(8208,5120 if k=='head'else 17408)and x.dtype==np.uint16,'shape')
            if l!=20 and k in ('head','z'):need(np.array_equal(x[anchors],blocks30(l)[0][k]),'old native')
            for j in range(0,len(x),512):need(np.isfinite(B17(x[j:j+512])).all(),'numeric')
    return dict(prompts=len(docs),tokens=int(offsets[-1]),boundaries=len(r['states']),positions=4,anchors=len(anchors),
        limit='Exact replay on old subjects, prompt-end heads and MLP only. No model change or causal estimates.')
def main31():
    act=sys.argv[1];need(act in ('plan','local','verify'),'mode')
    print(parent.now(),act,'preflight',flush=True)
    q=prior31();m=sites31();docs=docs31()
    need(len(docs)==8208 and digest(docs)==book(M31)['promptHash'],'identity')
    extra=dict(why='No full span states in the old 4 positions. B20/B33 gate vs up pairs for the whole population missing. Require 35x4 state hash equality on all rows, 786 repeated head and product anchors. No behavioral retest. All 8208 already seen.',
       spans=list(STATES31),gates=list(GATES31),heads=list(HEADS31),promptHash=digest(docs),
       test='Fixed mean over all name tokens, compare name-final and post-cue. Compare B33 actual product against gate and up and B20. B28/H6 and B30/H5 fixed before replay, control full heads. No selection on new names.')
    plan=plan31(q,__file__,extra,[M31],['p4508_local.py','p4440_order.py','p4469_cuda.py','p4530_native.py'])
    print(parent.now(),digest(plan),len(docs),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(N31,plan,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                run31(q,m,docs);save(d/'conclusion.json',review31(q,m,docs,False));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(N31/'offline_plan.json')==plan and book(N31)==review31(q,m,docs,act=='verify'),'verify')
    print(parent.now(),check31(N31),book(N31),flush=True)
if __name__=='__main__':main31()
