"""After prediction commit, measure B8:19 substeps, B26 V and actual name-value rescue."""
from p4582_predict import *
from p4582_fit import norm2
TEST=R82/'test1/local'
ARMS82=['E','own','alias','wrong','aliasNorm','wrongNorm','own26','alias26','wrong26']
def patch(t,L,x,ctx,idx,at,mask,ii,start):
    # Hold all QK and nonname V at E values. GQA evaluated on all seven suffix positions.
    (q,k,v),(qF,kF,vF)=ctx
    n=at[:,0]-start
    pos=t.arange(64,device='cuda')
    active=((pos>=start)&(pos<at[:,0:1]))[:,None,:,None]
    def donor(code):
        j=ii^code
        where=((pos-start+.5)*n[j,None]/n[:,None]).floor().long()
        where=where.clamp(min=0).minimum(n[j,None]-1)+start
        return vF.transpose(1,2)[j[:,None],where].transpose(1,2)
    own=vF
    alt=donor(2)
    bad=donor(6)
    def match(y):
        return (y.float()*(v.float().norm(dim=-1,keepdim=True)/y.float().norm(dim=-1,keepdim=True).clamp_min(1e-7))).to(v.dtype)
    mix=t.stack([v,own,alt,bad,match(alt),match(bad),own,alt,bad],1)
    z=t.where(active[:,None],mix,v[:,None])
    def exp(z):return z[:,None].expand(-1,9,-1,-1,-1)
    return attention(t,L,exp(from_pos(q,ii,at)),exp(k),z,exp(mask))
def evaluate(p,d):
    t,old,log=b.entry(d)
    rows=p['design']['panel']['rows']
    first=rows[0]['pos'][4]
    check_write(d,5*2**30)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        batches,m,rot=b.packed(t,net,old,rows)
        net.net.model.embed_tokens.to_empty(device='meta')
        ii=t.arange(8,device='cuda')
        cols=t.arange(64,device='cuda')[None,None,None]
        row=cols.transpose(-1,-2)
        for r in batches:r[2]=[r[0],r[0]];r[0]=None
        verify=np.load(ENTRY/'h8.npy',mmap_mode='r')
        for l in range(40):
            with net.block(l)as L:
                a=[];u=[];checks=[]
                for item in batches:
                    states,k,ref=item
                    off=m&~((row<=k[:,5,None,None,None])&col_condition(cols,row,first)) if l<8 else m
                    at=k[:,6:7]+t.arange(7,device='cuda')
                    if l==26:states=ref[1][ii[:,None],at][:,None].expand(-1,9,-1,-1)
                    ctx=[]
                    for j,h in enumerate(ref):
                        y,kv,post=core(t,net,L,h,rot,m if j==0 else off)
                        ref[j]=y;ctx.append(kv)
                        if j==0 and 7<=l<20:
                            a.append(pad(t,y)[:,first:first+11])
                            if l>=8:u.append(post[:,first:first+11])
                    if l<26:continue
                    if l==26:
                        a.append(t.stack([kv[2][:,::5,first:first+11].transpose(1,2).reshape(8,11,1024)for kv in ctx],2))
                    mask=cols<=at[:,None,:,None]
                    idx=at[:,None,None,:,None].expand(-1,9,40,-1,128)
                    angle=tuple(t.nn.functional.pad(z[ii[:,None],at].repeat(1,9,1),(0,0,0,1))for z in rot)
                    if l<32:
                        att=patch(t,L,states,ctx[::-1],idx,at,mask,ii,first)
                        x=pad(t,states.flatten(1,2))
                        z=finish80(t,L,x,att)
                        if l>26:
                            # Single B26 arms released into normal dynamics starting at B27.
                            natural=later(t,net,L,states,angle,ctx[1],mask,idx)
                            z[:,6:]=natural[:,6:]
                        else:checks.append((z[:,1:4]==z[:,6:]).all())
                    else:z=later(t,net,L,states,angle,ctx[1],mask,idx)
                    checks.append((z[:,0]==ref[1][ii[:,None],at]).all())
                    item[0]=z
                def pack(v):return bits82(t,t.cat(v))[valid(rows)]
                if l==7:need(np.array_equal(pack(a),verify),'blind hs8 drift')
                if u:
                    np.save(d/f's{2*l-15}.npy',pack(u));np.save(d/f's{2*l-14}.npy',pack(a))
                if l==26:
                    v=pack(a)
                    need(np.array_equal(v[np.nonzero(valid(rows))[1]==0,0],v[np.nonzero(valid(rows))[1]==0,1]),'first')
                    np.save(d/'v.npy',v)
                if checks:need(t.stack(checks).all().item(),f'replay B{l}')
            t.cuda.empty_cache();log(f'test B{l}',l+1,41)
        z=t.cat([t.cat([item[0][:,:,-1],t.stack([x[ii,item[1][:,7]] for x in item[2]],1)],1) for item in batches])
        del batches
        t.cuda.empty_cache()
        scores=b.p56.score56(t,net,z.contiguous(),lambda *args:None)[:,:,:11]
        need(np.isfinite(scores).all()and np.array_equal(scores[:,0],scores[:,-1]),'E scores')
        np.save(d/'score.npy',scores)
        log('done',41,41)
if __name__=='__main__':
    p=base82(sys.argv[-1])
    commit=jsonread(PRED/'commit.json')
    for key,h in commit['files'].items():check(PRED/key,h)
    for key,item in [('input',ENTRY/'index.json'),('panel',PANEL),('protocol',R82/'protocol.md'),('predictor',Path(__file__).with_name('p4582_predict.py')),('fit',FIT/'index.json')]:check(item,commit[key])
    p['design'].update(commit=sha(PRED/'commit.json'),arms=ARMS82+['F','E_replay'],scope='Frozen normal F, E prior-adjacent cut B0:7. B26 only or B26:31 fixed E QK/nonname V while patching name V. 7 suffix positions. Exact self replay. All names both ways. Local CUDA serial <1h.')
    p['code'][Path(__file__).name]=sha(Path(__file__))
    b.gpu.__globals__['D']=R82;b.gpu(p,evaluate)
