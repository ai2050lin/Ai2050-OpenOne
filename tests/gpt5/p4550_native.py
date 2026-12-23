"""P4550: intervene on source visibility and KV inputs. No selection by label."""
from p4550_base import *
from p4549_native import begin,diagnostics,finish
from p4541_bridge import pad,read8,native_scores
from p4508_local import b as runtime
BASIC='F 00 10 01 cueOff words header'.split()
INNER='inCue inCue0 inCue12 inList control'.split()
SWAPS='front tail allSwap V K'.split()
ARMS=dict(name=BASIC+INNER+SWAPS,ordinal=BASIC,alone=['F'])
PROBE=['F']+INNER
def entry(d):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4550);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    require(psutil.virtual_memory().available>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={memory()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        require(sec<2400 and t.cuda.mem_get_info()[0]>2**30 and psutil.virtual_memory().available>2**30,'resources')
        check_write(d,384*2**20)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=runtime.runtime_identity(),machine=t.cuda.get_device_name(),plan=sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4550,shared='IDXGIAdapter3 non-local',reserve_mib=384))
    return t,old,log
def make(t,mask,p):
    x,b,y,e,z,last,u,f=p.T[:,:,None,None,None]
    c=t.arange(64,device='cuda')[None,None,None];r=c.transpose(-1,-2)
    a=(c>=x)&(c<b);d=(c>=y)&(c<e)
    whole=(c>=x)&(c<z);cue=(c>=z)&(c<u)
    suffix=r>=u;asked=(r>=z)&~suffix
    ban={'00':(r>=z)&whole,'10':suffix&whole,'01':asked&whole,
         'cueOff':suffix&cue,'words':(r>=z)&(a|d),'header':(r>=z)&whole&~(a|d),
         'inCue':asked&cue&(c<r),'control':asked&(c>=2*z-r)&(c<z),
         'inList':(c<r)&((a&(r<b))|(d&(r<e)))}
    out={k:mask&~v for k,v in ban.items()}
    out['F']=mask
    change={'front':cue&(c<last),'tail':c==last,'allSwap':cue}
    return out,{k:v[:,0,0,:,None]for k,v in change.items()},(c<u)[:,0,0,:,None]
def collect(p,d,panel):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(a,h,s)in enumerate(heads)if a==l],[h for a,h,s in heads if a==l])for l,_,s in heads}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda');opp=ii^1
        bundles={}
        for style,arms in ARMS.items():
            rows=panel['styles'][style];hs,pos,mask,rot=prep(t,old,net,rows)
            bundles[style]=[]
            for j,(h,k) in enumerate(zip(hs,pos.split(8))):
                length=max(len(v['ids'])for v in rows[8*j:8*j+8])
                state=dict.fromkeys(arms,h[:,:length].contiguous())
                bundles[style].append((length,state,k,make(t,mask,k),begin(t,h,k)))
            del hs
        raw=t.empty((len(pos),len(PROBE),len(heads),64),device='cuda',dtype=t.float32)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for style,group in bundles.items():
                    for j,(length,state,k,(m,swap,prefix),idx)in enumerate(group):
                        for arm,compact in state.items():
                            x=pad(t,compact)
                            if arm in swap:x=t.where(swap[arm],natural[opp],x)
                            key=arm
                            if arm=='inCue0':key='inCue' if l<12 else 'F'
                            if arm=='inCue12':key='inCue' if 12<=l<24 else 'F'
                            if arm in SWAPS:key='F'
                            if arm in ('V','K'):
                                q,h,v=net.qkv(layer,x,rot)
                                a=swap['allSwap'][:,None]
                                if arm=='V':v=t.where(a,v[opp],v)
                                else:h=t.where(a,h[opp],h)
                                out=t.nn.functional.scaled_dot_product_attention(q,h,v,attn_mask=mask,scale=layer.self_attn.scaling)
                                y=finish(t,layer,x,out)
                            elif l in grab and arm in PROBE and style=='name':
                                out,_,qk,_v=diagnostics(t,net,layer,x,m[key],rot,idx)
                                ids,which=grab[l]
                                raw[8*j:8*j+8,PROBE.index(arm),ids,:]=qk[:,which,0,:]
                                y=finish(t,layer,x,out)
                                if j==0:require(t.equal(y,old.apply(layer,x,m[key],rot)),'native match')
                            else:y=old.apply(layer,x,m[key],rot)
                            if arm=='F':natural=x;clean=y
                            if arm in SWAPS:y=t.where(prefix,clean,y)
                            state[arm]=y[:,:length].contiguous()
                log('B'+str(l),l+1,41)
        result={'qk':raw.cpu().numpy()}
        for name,group in bundles.items():
            E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for _,state,k,_,_ in group])
            result[name+'H']=old.bits(E)
            result[name+'S']=native_scores(t,net,E,log)
            result[name+'R']=np.concatenate([read8(t,net,x).cpu().numpy() for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        require(all(np.isfinite(x).all()for x in result.values()),'finite')
        size=sum(x.nbytes for x in result.values())
        log('saving',41,41);require(size<360*2**20,'budget')
        np.savez(d/'field.npz',**result)
        print('bytes',size)
if __name__=='__main__':
    heads=read(SRC49/'freeze/local/freeze.json')['heads']
    p=protocol('native',dict(SPEC,cuda=True,arms=ARMS,probe=PROBE,heads=heads['early']+heads['ctrl'],
        swap='At every layer substitute other target inputs into suffix attention at all cue positions, all except last, last only, V alone or K alone. Retain original prefix. allSwap must reproduce opposite final state. Compare per-name integration with same-count preceding text and report both opposite directions. Not an edit.',guard='SDPA BF16. 8x64, compact right padding between blocks. QK float32 before masking. Prior frozen 8 vs 8 matched.'),['native'],['sample'])
    gpu(p,collect,panel())
