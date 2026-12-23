"""Disentangle early assembly windows and gather last-name unit writes for transfer tests."""
from p4560_base import *
ARMS='F E name03 name47 prefix03 prefix47'.split()
def run(p,d):
    t,old,log=entry(d);a,rows,ix=bank()
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=packed(t,net,old,rows);blocks=[]
        for x,k,_ in batches:
            choices=maskset(t,k,m)
            blocks.append([[x],k,positions(t,k,x.shape[1])[0],choices[1],choices[4]])
        del batches
        w=max(len(r['ids'])for r in rows)
        def dump(l):
            if l in (8,20):
                h=t.cat([t.stack([pad(t,z)[:,:w]for z in r[0][:2]],1)for r in blocks])
                np.save(d/('state'+str(l)+'.npy'),freeze(t,h));del h
            vals=t.cat([t.stack([(u.float()*r[2][:,:,None]).sum(1)for u in r[0]],1)for r in blocks])
            oldsum=np.load(SRC59/'retest/local'/('names'+str(l)+'.npy'),mmap_mode='r')
            names=vals.cpu().numpy()
            np.save(d/('pool'+str(l)+'.npy'),names)
            gap=np.max(np.abs(names[:,:2]-oldsum[ix]))
            print('pool',l,float(gap),flush=True)
            require(np.allclose(names[:,:2],oldsum[ix],rtol=1.e-6,atol=1.e-5),'sum')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                zlast=[]
                for j,r in enumerate(blocks):
                    states,k,name,cut,pref=r;size=name.shape[1]
                    if l==0:states.extend([states[0]]*5)
                    ms=[m,cut,cut if l<4 else m,cut if l>=4 else m,pref if l<4 else m,pref if l>=4 else m]if l<8 else [m]*6
                    ys=[];zs=[]
                    for b,h in enumerate(states):
                        x=pad(t,h)
                        if 8<=l<20 and b<2:
                            y,_,z=compute(t,net,layer,x,m,rot)
                            zs.append(z[ii,k[:,5]])
                            if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'gates')
                        else:y=old.apply(layer,x,ms[b],rot)
                        ys.append(y[:,:size].contiguous())
                    if zs:zlast.append(t.stack(zs,1))
                    r[0]=ys
                if zlast:np.save(d/('z'+str(l)+'.npy'),freeze(t,t.cat(zlast)))
                if l+1 in [8,12,16,20]:dump(l+1)
                log('B'+str(l),l+1,41)
                if l<20:check_write(d,(3900 if l<8 else 2600)*2**20)
        h=t.cat([t.stack([x[ii,r[1][:,-1]] for x in r[0]],1)for r in blocks])
        s=p56.score56(t,net,h,log)
        log('saving',41,41);np.savez(d/'field.npz',score=s)
        require(np.array_equal(s[:,:2],baseline())and np.isfinite(s).all(),'score')
        mono=np.array([r['pos'][4]==r['pos'][5]for r in rows])
        require((s[mono]==s[mono,:1]).all(),'one token')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,budgetMiB=5500,
        method='Name query cuts of earlier name tokens in B0..3 or B4..7. Controls same count nearest prefix edges per query in each interval. Not distance or energy matched. F/E scores exact, 4 sum states P4559 rtol 1e-6 atol 1e-5. BF16 final-name-position gated product z for F/E at each B8..19, exact states hs8 and hs20 for independent interventions. Keep 20GiB reserve.',
        test='Compare F vs E and windows on both F-perfect and all primary owners, same-color pair contrast vs F relative to E, and centered vs native retrieval on strict 42 at hs16/20. Require damage lower bound over prefix and competing early interval across both forms for localization. Test focus separately, not general priority. No identification from a hue match.')
    gpu(protocol('early',spec,['early']),run)
