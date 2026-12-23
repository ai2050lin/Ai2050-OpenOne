"""P4551. Frozen native cue cuts, in-situ restoration and separate isolated donor branches."""
from p4551_base import *
from p4549_native import begin,finish
from p4541_bridge import pad,read8,native_scores
from p4508_local import b as runtime
from p4550_native import make
ARMS='F C early middle late M self S W X Y K V KV'.split()
FIRST=ARMS[:6]
def entry(d):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4551);t.set_float32_matmul_precision('highest')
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
        receipt=None,offline=True,seed=4551,shared='IDXGIAdapter3 non-local',reserve_mib=384))
    return t,old,log

def masked_output(t,layer,q,k,v,m):
    return t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=m,scale=layer.self_attn.scaling)
def at12(t,ii,k,k0,states,isolated,blob):
    loc=t.arange(states['F'].shape[1],device='cuda')[None,:]
    start=k[:,4,None];end=k[:,5,None]
    keep=(loc>=start)&(loc<=end)
    states['self']=t.where(keep[...,None],states['F'],states['C'])
    ck=states['C'];opp=ii^1
    source0,source1=isolated
    clean=states['F']
    # Keep the native last piece and all 4 independent single-name donor spans per pair.
    blob['terminal'].append(t.stack([v[ii,k[:,5]] for v in [clean,ck]],1))
    blob['single'].append(t.stack([v[(ii&2)==0][((t.arange(v.shape[1],device='cuda')[None,:]>=k0[:,4,None])&(t.arange(v.shape[1],device='cuda')[None,:]<=k0[:,5,None]))[(ii&2)==0]]for v in isolated],1))
    delta=source0.float()-source1.float()
    metrics=[]
    for switch,a,b in [(0,'S','W'),(4,'X','Y')]:
        src=ii^switch
        lo=k0[src,4,None];hi=k0[src,5,None]
        index=lo+((2*(loc-start)*(hi-lo)+(end-start))//(2*(end-start)))
        index=index.clamp(0,delta.shape[1]-1)
        raw=delta[src[:,None],index]*keep[...,None]
        rms=raw.square().sum((1,2),keepdim=True)
        factor=((rms+rms[opp])*.5/rms.clamp_min(1.e-25)).sqrt()
        shift=raw*factor
        for tag,x in [(a,shift),(b,shift[opp])]:
            states[tag]=(ck.float()+x).to(ck.dtype)
            dose=states[tag].float()-ck.float()
            diff=clean.float()-ck.float()
            metrics.append(t.stack([rms[:,0,0],factor[:,0,0],dose.square().sum((1,2)),diff.square().sum((1,2)),(dose*diff).sum((1,2))],-1))
    blob['dose'].append(t.stack(metrics,1))
    for tag in ['K','V','KV']:states[tag]=ck
def collect(p,d,data):
    t,old,log=entry(d)
    heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        ii=t.arange(8,device='cuda');pos0={};batches={}
        for style,rows in data['styles'].items():
            hs,pos,mask,rot=prep(t,old,net,rows)
            batches[style]=[];pos0[style]=pos.split(8)
            for j,x in enumerate(hs):
                width=max(len(v['ids'])for v in rows[j*8:j*8+8])
                batches[style].append(x[:,:width].contiguous())
            del hs
        states=[dict.fromkeys(FIRST,x)for x in batches['name']]
        solo=[[x,x]for x in batches['alone']]
        phrase=batches['phrase'];del batches
        idx=[begin(t,None,k)for k in pos0['name']]
        blocked={key:[make(t,mask,k)[0]['inCue']for k in pos0[key]]for key in ['name','alone']}
        blob={'terminal':[],'dose':[],'single':[]}
        QK=t.full((len(pos),len(ARMS),len(heads),2),t.nan,device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,state in enumerate(states):
                    k=pos0['name'][j];cue=(k[:,4,None]<=t.arange(64,device='cuda'))&(t.arange(64,device='cuda')<k[:,6,None])
                    if l<12:
                        for i,x0 in enumerate(solo[j]):
                            m=mask if i==0 else blocked['alone'][j]
                            solo[j][i]=old.apply(layer,pad(t,x0),m,rot)[:,:x0.shape[1]].contiguous()
                    if l==12:
                        at12(t,ii,k,pos0['alone'][j],state,solo[j],blob)
                        solo[j]=None
                    for i,(key,x0)in enumerate(state.items()):
                        x=pad(t,x0)
                        cut=(key in ('C','M')and l<12)or (l<12 and key==['early','middle','late'][l//4])
                        m=blocked['name'][j]if cut else mask
                        if l<12 and key in ('F','M'):
                            q,h,v=net.qkv(layer,x,rot)
                            out=masked_output(t,layer,q,h,v,m)
                            a=x+layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
                            mlp=layer.mlp(layer.post_attention_layernorm(a))
                            if key=='F':ref=mlp
                            else:mlp=t.where(cue[...,None],ref,mlp)
                            y=a+mlp
                            if key=='F'and j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'mlp replay')
                        elif l in grab or (12<=l<24 and key in ('F','K','V','KV')):
                            q,h,v=net.qkv(layer,x,rot)
                            if key=='F':rk=h;rv=v
                            if key in ('K','KV'):h=t.where(cue[:,None,:,None],rk,h)
                            if key in ('V','KV'):v=t.where(cue[:,None,:,None],rv,v)
                            y=finish(t,layer,x,masked_output(t,layer,q,h,v,m))
                            if j==0 and key=='F':require(t.equal(y,old.apply(layer,x,m,rot)),'head replay')
                            if l in grab:
                                indices,which=grab[l]
                                _,where,left,right,seen=idx[j]
                                fq=q.transpose(1,2)[ii,k[:,5]][:,which,None,:].float()
                                raw=(fq@h[:,which].float().transpose(2,3))*layer.self_attn.scaling
                                u,w,f0=[raw.masked_fill(~valid,-t.inf).logsumexp(-1)[:,:,0]for valid in [left,right,seen[:,:,:1]]]
                                QK[j*8:j*8+8,i,indices,:]=t.stack([u-w,(t.logaddexp(u,w)-f0).exp()],-1)
                        else:y=old.apply(layer,x,m,rot)
                        state[key]=y[:,:x0.shape[1]].contiguous()
                    a0=phrase[j];phrase[j]=old.apply(layer,pad(t,a0),mask,rot)[:,:a0.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
        result={'qk':QK.cpu().numpy(),'terminal':old.bits(t.cat(blob['terminal'])),'single':old.bits(t.cat(blob['single'])),'dose':t.cat(blob['dose']).cpu().numpy()}
        finals=[]
        for j,state in enumerate(states):
            require(list(state)==ARMS,'arm indices')
            a=pos0['name'][j];b=pos0['phrase'][j]
            finals.append(t.stack([x[ii,a[:,-1]]for x in state.values()]+[phrase[j][ii,b[:,-1]]],1))
        E=t.cat(finals);result['last']=old.bits(E)
        result['score']=native_scores(t,net,E,log)
        result['fp']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        require(all(np.isfinite(v).all()for v in result.values()),'finite')
        size=sum(z.nbytes for z in result.values());require(size<=370*2**20,'budget')
        log('saving',41,41);np.savez(d/'field.npz',**result)
        print('bytes',size,flush=True)
if __name__=='__main__':
    heads=read(SRC50/'native/offline_plan.json')['design']['heads']
    p=protocol('native',dict(SPEC,cuda=True,arms=ARMS,heads=heads,fields='score/fp/last additionally include phrase after main arms. terminal [F,C]. single ordered by pair then 0,1,4,5 and concatenated native cue pieces [F,C]. S,W isolated same spelling true/partner. X,Y other name true/partner. donor-only difference at h12. K/V/KV replace clean cue projections for B12..23 at all consumers. M restores clean MLP output at cue B0..11. dose source norm2, scale, actual norm2, ideal norm2, dot. No tuning.'),['native'],['roster'])
    gpu(p,collect,roster())
