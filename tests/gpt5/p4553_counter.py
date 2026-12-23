"""Predict list cue selection and its causal shifts using isolated names only."""
from p4553_base import *
from p4553_natural import entry,packed
from p4553_edge import masked_output
def mapping(docs,keep):
    items=[docs['test'][i]for i in keep];bank=roster53()['bank']
    sub=sorted(set(k for v in items for k in v['subj']));owner={v['id']:i for i,v in enumerate(bank)}
    loc={k:i for i,k in enumerate(sub)}
    data=[docs['alone'][owner[i]*6+k]for i in sub for k in range(6)]
    index=[]
    for i in keep:
        a=docs['test'][i]['subj']
        for j in range(8):
            row=docs['pairs'][i*8+j];p=row['pos'];r=j//4;o=j//2%2
            spans=[]
            for k,kind,u,v in [(a[j%2],2,p[4],p[6]),(a[o],r,p[0],p[1]),(a[1-o],r,p[2],p[3])]:
                ix=loc[k]*6+kind*2
                for fr in range(2):
                    x=data[ix+fr]
                    require(x['ids'][x['pos'][4]:x['pos'][6]]==row['ids'][u:v],'source')
                spans.append([ix,u,v])
            index.append(spans)
    return data,np.array(index)
def unrotated(t,layer,x,k,heads,net,rot,ii,check,n):
    a=layer.self_attn;h=layer.input_layernorm(x)
    q=a.q_norm(a.q_proj(h).view(8,64,40,128)).transpose(1,2)
    v=a.k_norm(a.k_proj(h).view(8,64,8,128)).transpose(1,2)
    if check:
        q0,k0,_=net.qkv(layer,x,rot)
        require(t.equal(rotate(t,q,rot[0][:,None],rot[1][:,None]),q0),'query rotation')
        require(t.equal(rotate(t,v,rot[0][:,None],rot[1][:,None]),k0[:,::5]),'key rotation')
    query=q.transpose(1,2)[ii,k[:,5]][:,heads]
    idx=(k[:,4:5]+t.arange(n,device='cuda')[None,:]).clamp_max(63)
    key=v.transpose(1,2)[ii[:,None],idx][:,:,[j//5 for j in heads]]
    return query,key
def rotate(t,x,c,s):
    a,b=x.chunk(2,dim=-1)
    return x*c+t.cat((-b,a),-1)*s
def project(t,layer,rot,index,Qs,Ks,n):
    y=[]
    for sample in index.split(128):
        ix,start,end=sample.unbind(-1)
        pos0=end[:,0]-1;pos=start[:,1:,None]+t.arange(n,device='cuda')
        valid=pos<end[:,1:,None]
        co,si=[a[0]for a in rot]
        out=[]
        for fr in [0,1]:
            qq=[rotate(t,q[ix[:,0]+fr],co[pos0,None],si[pos0,None]).float()for q in Qs]
            kk=[rotate(t,k[ix[:,1:]+fr],co[pos][...,None,:],si[pos][...,None,:]).float()for k in Ks]
            ratios=[]
            for q,k in [(0,0),(1,0),(0,1),(1,1)]:
                dot=(qq[q][:,None,None]*kk[k]).sum(-1)*layer.self_attn.scaling
                x=dot.masked_fill(~valid[...,None],-t.inf).logsumexp(2)
                ratios.append(x[:,0]-x[:,1])
            out.append(t.stack(ratios,1))
        y.append(t.stack(out,1))
    return t.cat(y)
def collect(p,d,data,ind):
    t,old,log=entry(d);heads=p['design']['heads']
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        chunk,mask,rot=packed(t,net,old,data)
        bundles=[(k,make(t,mask,k)[0]['inCue'],[x,x])for x,k,_ in chunk];del chunk
        index=t.tensor(ind,device='cuda');n=int((ind[:,:,2]-ind[:,:,1]).max())
        require(np.max(ind[:,:,1])+n<64,'bounds')
        vals=t.full((len(ind),2,4,len(heads)),t.nan,device='cuda')
        limit=max(grab)+1;log('ready',1,limit)
        for l in range(limit):
            with net.block(l)as layer:
                if l<2:
                    h=read(SRC52/f'native/local/B{l}.json')['H']
                    sel=t.zeros(40,dtype=t.bool,device='cuda');sel[h]=True
                buffers=[[],[]]
                for j,(k,ban,states)in enumerate(bundles):
                    for r,small in enumerate(states):
                        x=pad(t,small)
                        if l in grab:buffers[r].append(unrotated(t,layer,x,k,grab[l][1],net,rot,ii,j==0,n))
                        if l==limit-1:continue
                        if l<2 and r:
                            q,w,v=net.qkv(layer,x,rot)
                            y=finish(t,layer,x,t.where(sel[None,:,None,None],masked_output(t,layer,q,w,v,ban),masked_output(t,layer,q,w,v,mask)))
                        else:y=old.apply(layer,x,mask,rot)
                        states[r]=y[:,:small.shape[1]].contiguous()
                if l in grab:
                    Q,K=[[t.cat([v[r]for v in buf])for buf in buffers]for r in [0,1]]
                    vals[:,:,:,grab[l][0]]=project(t,layer,rot,index,Q,K,n)
                log('B'+str(l),l+1,limit)
        require(t.isfinite(vals).all().item(),'finite')
        log('saving',limit,limit)
        np.savez(d/'forecast.npz',index=ind,odds=vals.cpu().numpy())
if __name__=='__main__':
    docs=read(D/'natural/local/inputs.json');keep=read(D/'edge/local/sample.json')
    data,ind=mapping(docs,keep)
    spec=dict(SPEC53,cuda=True,heads=read(D/'edge/offline_plan.json')['design']['heads'],forecast='Post-hoc after isolated-context correlation. New counterfactual forecasts, no list in forward or future colors. P4550 predicted natural selection from old names. Now also predict B0/B1 interventions from separately cutting each isolated name in both frames. For each target and candidate get normalized q / k at actual frozen head from isolated sources, rotate using the positions in each real list, predict logsumexp difference. Compare mean of two frames F, target cut, list cut and both against actual in 128 retained pairs. Predict signed D, history minus current D and cut minus F. Compare sign vs chance, control heads, cosine hs12/20, gain R vs unchanged, across families and same-color. No using outcomes to adjust. 23 blocks only. Subsets exploratory.')
    gpu(protocol('counter',spec,['natural','edge','counter'],['material','natural','edge']),collect,data,ind)
