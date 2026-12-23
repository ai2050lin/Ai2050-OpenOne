"""P4561 same-name, opposite-focus, alternate-name and wrong-donor rescue at the last name token."""
from p4561_heads import *
LABELS=['F','off02']
for side in ['02','0','2']:
    for name in (['own','frame','alt','altFrame','wrong','wrongFrame','wrongAlt','wrongAltFrame'] if side=='02' else ['own','wrong','alt','wrongAlt']):
        LABELS.append(name+side)
def mapping():
    k=kernel();N=len(LABELS);source=np.arange(1336);who=np.tile(source[:,None],(1,N))
    enabled=np.zeros((2,N),bool)
    for j,tag in enumerate(LABELS[2:],2):
        enabled[:,j]=[tag.endswith(('02','0')),tag.endswith('2')]
        other=(4*k['wrong'][source//4]+source%4) if tag.startswith('wrong') else source
        who[:,j]=other^(2*int('alt'in tag.lower())+int('frame'in tag.lower()))
    require(all(np.array_equal(np.sort(col),source) for col in who.T),'donor bijective')
    return who,enabled
def endpoint(t,net,layer,blocks,rot,m,ii,heads):
    result=[]
    for s,k,*_ in blocks:
        q,K,V=net.qkv(layer,pad(t,s),rot)
        f=masked_output(t,layer,q,K,V,m)
        result.append(f.transpose(1,2)[ii,k[:,5]][:,heads].contiguous())
    return t.cat(result)
def forward(t,net,layer,state,rot,mask,context,pattern):
    # [8,3,20,d] row, branch, local time; before SDPA restore original 64 source positions.
    x=pad(t,state.flatten(1,2));q,k,v=net.qkv(layer,x,rot)
    def split(y):return y[:,:,:60].reshape(8,40,3,T,128).transpose(1,2).transpose(2,3).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):return t.cat([c[:,:,:START],split(y),c[:,:,START+T:]],2).transpose(1,2).contiguous().transpose(1,2)
    q=split(q);k=merge(context[0],k);v=merge(context[1],v)
    f=masked_output(t,layer,q,k,v,mask[0])
    if pattern is not None:
        heads,at,alt,enable,which=pattern
        g=masked_output(t,layer,q,k,v,mask[1])
        f=t.where(which[:,None,None,None],g,f)
        row=t.arange(24,device='cuda')[:,None]
        idx=(row,heads[None,:],at[:,None])
        f[idx]=t.where(enable[:,None,None],alt,f[idx])
    h=f.transpose(1,2).reshape(8,60,5120)
    y=x+layer.self_attn.o_proj(pad(t,h))
    z=y+layer.mlp(layer.post_attention_layernorm(y))
    return z[:,:60].reshape(8,3,T,5120).contiguous()
def run(p,d):
    names=LABELS;who,flag=mapping();a,rows=inputs();n=len(rows)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,START:START+T].repeat(1,3,1),(0,0,0,4))for z in rot)
        donor=t.tensor(who,device='cuda');enable=t.tensor(flag,device='cuda')
        pick={l:t.tensor(ranks()[l][:2],device='cuda') for l in (0,2)}
        count=len(names)//3
        selects=[(t.arange(i*3,i*3+3,device='cuda')!=0).repeat(8)for i in range(count)]
        blocks=[]
        for x,k,_ in batches:
            cut=maskset(t,k,m)[1]
            mm=[z[:,:,START:START+T].repeat_interleave(3,0)for z in [m,cut]]
            tail=pad(t,x)[:,None,START:START+T].expand(-1,3,-1,-1)
            where=positions(t,k,START+T)[0][:,START:]
            blocks.append([x,k,where,cut,mm,[tail]*count])
        del batches
        native=[]
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                if l in pick:
                    values=endpoint(t,net,layer,blocks,rot,m,ii,pick[l])
                    native.append(values.float().cpu().numpy())
                for j,r in enumerate(blocks):
                    s,k,where,cut,mm,branches=r
                    x=pad(t,s)
                    q,K,V=net.qkv(layer,x,rot)
                    f=masked_output(t,layer,q,K,V,m)
                    y=finish(t,layer,x,f)
                    if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    r[0]=y[:,:s.shape[1]].contiguous()
                    context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    for i in range(len(branches)):
                        pat=None
                        if l in pick:
                            col=slice(i*3,i*3+3)
                            pat=(pick[l],(k[:,5]-START).repeat_interleave(3),values[donor[8*j:8*j+8,col].flatten()],
                                 enable[l//2,col].repeat(8),selects[i])
                        branches[i]=forward(t,net,layer,branches[i],angle,mm,context,pat)
                    replay[l,j]=((branches[0][:,0]!=y[:,START:START+T])&(t.arange(T,device='cuda')[None,:,None]+START<=k[:,7,None,None])).sum()
                require(not replay[l].any().item(),'branch replay '+str(l))
                log('B'+str(l),l+1,41)

        h=t.cat([t.cat([q[ii,:,r[1][:,7]-START]for q in r[5]],1)for r in blocks])
        del blocks,branches,r
        s=p56.score56(t,net,h,log)
        v=dict(score=s,terminal=np.stack(native),donor=who,enabled=flag,replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**v)
        require(np.array_equal(s[:,:2],field('heads')['score'][:,[0,3]]),'reference F and off')
        null=~kernel()['ok'].repeat(4)
        for j,key in enumerate(names):
            if key.startswith('wrong'):
                correct=key[5:];correct=correct[0].lower()+correct[1:]
                if correct.isdigit():correct='own'+correct
                require(np.array_equal(s[null,j],s[null,names.index(correct)]),'same donor')
        require(all(np.isfinite(q).all()for q in v.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,budgetMiB=256,arms=LABELS,
      method='New exploratory panel after heads. In off02 restore only final-name attention head outputs before W_O at B0 H14/10 and/or B2 H19/16, with natural donor activation. Same recipient for all other tokens and heads, all subsequent computations live. Donors correct name, same other-focus, opposite name, opposite name plus focus, or analogous same-genus same-hue wrong donors by P4560 length matching. No color terms in prompt or intervention. F and off02 replay bits. Null wrong=self on unmatched. Whole-head vectors carry current-piece and prefix effects too.',
      decision='210 owners with paired F-perfect unrelated donor of same genus/hue, subset 66 length-equal, 33 strict query and 7 intersection descriptive. Per-owner G relative to F vs off02 SSE with family bootstrap, top answers rescued and collateral. Require positive own minus wrong, then alt minus wrongAlt and altFrame minus wrongAltFrame in both forms in main panel; require same directions with bounds in equal-length and strict before generalizing. Check joint vs single, H separately. Do not treat null alt as absence of information.')
    gpu(protocol('donor',spec,['donor','heads'],['heads']),run)
