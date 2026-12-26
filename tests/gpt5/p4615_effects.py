from p4615_score import *
def run():
    check_write(T,1<<24)
    d=good(T/'joint1')
    arms=read(d/'design.json')['arms']
    old=good(T/'causal1')
    ids=[read(old/'design.json')['arms'].index(a) for a in arms]
    before=np.load(old/'scores.npy').astype(float)[ids,:,12:,:]
    after=np.load(d/'scores.npy').astype(float)
    def scores(x):
        sh=x.shape
        return margin(x.transpose(2,0,1,*range(3,x.ndim)),pairs[12:]).transpose(1,2,0,*range(3,x.ndim-1))
    g=scores(after)-scores(before)[...,None]
    # arms, question, family, name form, receiving species, teaching species
    g=g.reshape(len(arms),2,20,2,2,2)
    own=g[...,[0,1],[0,1]]
    near=g[...,[1,0],[0,1]]
    D=(own-near)/2;C=(own+near)/2
    ok=np.array(read(T/'causal.json')['ok'])[12:]
    cand=np.load(T/'qwen_kernel.npz')
    save=dict(d=D,c=C,names=np.array(arms))
    output={}
    for tag,ix in [('all',np.ones(20,bool)),('pass',ok)]:
        avgd=D.mean((1,4))[:,ix];avgc=C.mean((1,4))[:,ix]
        sc=dict(N=int(ix.sum()),effect={},diff={},forecast={})
        for i,k in enumerate(arms):
            sc['effect'][k]=dict(C=ci(avgc[i]),D=ci(avgd[i]),loss=ci(avgd[0]-avgd[i]),rms=np.sqrt(((D[i]-D[0])[:,ix]**2).mean((0,1,3))).tolist())
        for k,m in [('M','Ma'),('H','Ha'),('Me','Mae'),('He','Hae'),('M','MfixH'),('M','MfixAll'),('MfixHa','MfixH'),('noRoute','onlyH'),('onlyHa','onlyH')]:
            sc['diff'][k+'-'+m]=ci(avgd[arms.index(m)]-avgd[arms.index(k)])
        for j in [0,1]:
            y=D[0,:,:,j].transpose(1,0,2)[ix]
            fields=[cand[k][12:,0,:,(1+j*3):(3+j*3)].transpose(0,2,1)[ix]for k in ['difference','mix','pred']]
            def mse(p):return ((p-y)**2).mean((1,2))
            e0,ed,em,ep=[mse(x)for x in [0,*fields]]
            sc['forecast'][str(j)]=dict(rms=[float(x.mean()**.5)for x in [e0,ed,em,ep]],gain=ci(e0-ep),addT=ci(em-ep),addM=ci(ed-ep))
        output[tag]=sc
    np.savez(T/'CD.npz',**save);write(T/'joint.json',output)
    print(output['all']['forecast'])
    print(output['all']['diff'])
if __name__=='__main__':run()
