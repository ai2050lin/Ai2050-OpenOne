"""Fixed-head internal controls. No need for clean donors in the only / off tests."""
from p4552_base import *
from p4552_native import entry,masked_output,ARMS
from p4549_native import diagnostics
KEYS='F C H only refOnly off refOff otherV flat meanV'.split()
def fixed(t,layer,ii,q,k,v,mask,target,ids,clean):
    # Add perturbation in FP32 to the actual BF16 SDPA value. The current position is never replaced.
    a=t.arange(64,device='cuda')
    pair=target[:,None,:,None]&target[:,None,None,:]&(a[:,None]>a[None,:])
    score=(q[:,ids].float()@k[:,ids].float().transpose(-1,-2))*layer.self_attn.scaling
    prob=score.masked_fill(a[None,:]>a[:,None],-t.inf).softmax(-1)
    w=v[:,ids].float();base=clean[:,ids].float()
    err=(prob@w-base).abs()
    mass0=prob*pair;flat=pair.float()*mass0.sum(-1,keepdim=True)/pair.sum(-1,keepdim=True).clamp_min(1)
    delta=mass0@(w[ii^1]-w)
    trans=(flat-mass0)@w
    control=t.stack([err.max(),(flat.sum(-1)-mass0.sum(-1)).abs().max(),delta.square().sum(),trans.square().sum(),
            ((prob@w-base).square()*target[:,None,:,None]).sum(),(base.square()*target[:,None,:,None]).sum()])
    altered={}
    for key,add in [('otherV',delta),('flat',trans),('meanV',delta*.5)]:
        altered[key]=clean.clone();altered[key][:,ids]=(base+add).bfloat16()
    return altered,control
def collect(p,d,data):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        hs,pos,mask,rot=prep(t,old,net,data['rows'])
        bundle=[];n=len(hs);checks=[]
        for j,(x,k)in enumerate(zip(hs,pos.split(8))):
            width=max(len(v['ids'])for v in data['rows'][j*8:j*8+8])
            ar=t.arange(64,device='cuda')[None,:];target=(ar>=k[:,4,None])&(ar<=k[:,5,None])
            require(t.equal(target,target[ii^1]),'aligned')
            bundle.append((k,make(t,mask,k)[0]['inCue'],target,begin(t,x,k),dict.fromkeys(KEYS,x[:,:width].contiguous())))
        del hs
        qk=t.full((n*8,len(KEYS),16,2),t.nan,device='cuda');log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                if l<4:
                    rec=read(D/f'native/local/B{l}.json')
                    def flags(key):
                        flag=t.zeros(40,device='cuda',dtype=t.bool);flag[rec[key]]=True
                        return flag[None,:,None,None]
                    H=flags('H');J=flags('Hctrl')
                for j,(k,ban,target,idx,state)in enumerate(bundle):
                    for a,(key,small)in enumerate(state.items()):
                        x=pad(t,small)
                        if l<4:
                            q,h,v=net.qkv(layer,x,rot)
                            if key in ['only','refOnly','off','refOff']:
                                sel=H if key in ['only','off']else J
                                take=sel if key in ['only','refOnly']else ~sel
                                out=t.where(take,masked_output(t,layer,q,h,v,mask),masked_output(t,layer,q,h,v,ban))
                            elif key=='F':
                                out=natural=masked_output(t,layer,q,h,v,mask)
                                alt,check=fixed(t,layer,ii,q,h,v,mask,target,rec['H'],natural)
                                checks.append(check)
                            else:
                                out=masked_output(t,layer,q,h,v,ban)
                                if key!='C':
                                    out=t.where(H&target[:,None,:,None],natural if key=='H'else alt[key],out)
                            y=finish(t,layer,x,out)
                        elif l in grab:
                            out,g,_,_=diagnostics(t,net,layer,x,mask,rot,idx)
                            ids,which=grab[l];qk[8*j:8*j+8,a,ids,:]=g[:,which,0,:]
                            y=finish(t,layer,x,out)
                        else:y=old.apply(layer,x,mask,rot)
                        state[key]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,*_,state in bundle])
        result=dict(qk=qk.cpu().numpy(),validation=t.stack(checks).cpu().numpy(),score=native_scores(t,net,E,log))
        result['fp']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        z=np.load(D/'native/local/field.npz')
        for k in ['qk','score','fp']:require(np.array_equal(z[k][:,[ARMS.index(key)for key in KEYS[:3]]],result[k][:,:3]),k)
        a=result['validation'];require(a[:,1].max()<1.e-6 and a[:,4].sum()/a[:,5].sum()<1.e-4,'attention drift')
        require(sum(v.nbytes for v in result.values())<10*2**20 and all(np.isfinite(v).all()for v in result.values()),'size')
        log('saving',41,41);np.savez(d/'field.npz',**result)
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=KEYS,heads=read(D/'native/offline_plan.json')['design']['heads'],followup='Exposed P4552 H rescued but Hctrl mass imbalance up to .316 per head. All 97 pairs, fixed H and Hctrl. F C H exact repeat. Only chosen heads see earlier cue or all except those, computed from own states without clean patches. H rescue with exactly the same attention and earlier V replaced by opposite or paired mean, or uniform within earlier cue with same attention mass. FP32 adjustment added to BF16. Compare H over otherV, flat, meanV, only over refOnly, refOff over off. Require both registers and same-color lower>0 and >.5 for strong restoration. No conclusion about unique identity. Up to 10 MiB, serial CUDA. No training.')
    gpu(protocol('heads',spec,['native','heads'],['native','measure']),collect,bench())
