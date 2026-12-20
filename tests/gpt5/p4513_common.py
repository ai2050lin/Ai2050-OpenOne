"""Post hoc after old hits vs interaction discrepancy. Does K move both donor readouts together?"""
from p4513_wording import *
COMMON=BASE13/'common'
def common_spec():
    return dict(basis='Diagnostic after old data, defined while wording runs. Same receiver, fixed absolute donor organ, pair the two species donors. Compare scalar common term and differential responses, on centered ten and eleven colors. Do not infer factual accuracy.',goal='If K has a large shift common to both donor pins it could give endpoint wins without transfer of D. Test >.75 share lower>.5 across all; focus predicts mean with R>.5 signed lower>.5 gain .10 lower>0 vs competition. Compare changes across precision. Report paired queryHeld vs PKV hits with other channels and losses. No new hyperparameters.',attention=file_sha(D13/'index.json'),wording=file_sha(FR13/'offline_plan.json'),code=file_sha(Path(__file__)))
def response13(q,log):
    verify_new(q);need(common_spec()==read(BASE13/'common_spec.json'),'scope')
    result={};rows=[];cases=[];tops={};dr=draw12(q);f=fam(q)
    for idx,(d,frames) in enumerate([(D13,FRAMES),(FD13,['botany'])]):
        z=np.load(d/'scores.npz')
        for j,fr in enumerate(frames):
            first={};s=slice(j*680,(j+1)*680);labels=[]
            for mode,pan in data07(d):
                y=z[mode][s,...,:11]
                labels.append(np.where((y==y.max(-1,keepdims=True)).sum(-1)==1,y.argmax(-1),-1))
                for space in ('ten','eleven'):
                    w=pan[space][s].reshape(85,2,4,32,4,-1)
                    for r in [0,1]:
                        for p in [0,1]:
                            tag='_'.join([mode,fr,str(r),str(p),space])
                            a=2*(p^r)
                            delta=w[:,r,:,:,a:a+2]-w[:,r,:,4:5,a:a+2]
                            sums=delta.mean(-2);gap=delta[...,1,:]-delta[...,0,:]
                            energy=norm(delta[:,:,5])
                            left=2*norm(sums[:,:,5]);right=.5*norm(gap[:,:,5])
                            eq(energy,left+right)
                            reg=result[tag]=dict(share=ratio(left,energy,f))
                            for label,x in [('main',sums),('gap',gap)]:
                                t=x[:,:,5];focus=x[:,:,8];other=x[:,:,9];query=x[:,:,18]
                                reg[label]=trial12(dr,t,focus,other)
                                reg[label+'Held']=trial12(dr,t,query,other)
                                rows.append(simple12(tag,2526,label,reg[label]))
                                if mode=='native':first[tag+label]=t
                                else:
                                    v=first[tag.replace('tail32','native')+label]
                                    reg[label+'C']=ratio(2*dot12(t,v),norm(t)+norm(v),f)
                                    reg[label+'Cross']=score0(v,t)
                            if space=='ten':
                                for g in range(85):cases.append(dict(case=tag+'_'+str(g),family=f[g],den=energy[g],common=left[g],difference=right[g]))
            best=np.where(labels[0]==labels[1],labels[0],-1)
            valid=(best[:,1]>=0)&(best[:,3]>=0)
            change=valid&(best[:,1]!=best[:,3]);same=valid&~change
            count=lambda m:m.reshape(85,-1).sum(1)
            hit=lambda i:best[:,i]==best[:,3]
            rr=tops[fr]={}
            for h in ['PV','PKV','focus','competition','K25','K26','K5','queryHeld','queryOnly']:
                i=ARM.index(h)
                rr[h]=dict(changed=int(change.sum()),same=int(same.sum()),hit=int((change&hit(i)).sum()),keep=int((same&hit(i)).sum()),
                    gain=ratio(count(change&hit(i))-count(change&hit(5)),count(change),f),
                    extra=int((change&hit(i)&~hit(5)).sum()),lost=int((change&~hit(i)&hit(5)).sum()))
            log(fr,1+idx*2+j,3)
    return dict(panels=result,top=tops),cases,rows
if __name__=='__main__':
    import sys
    if sys.argv[1]=='plan':b.host.freeze(BASE13/'common_spec.json',common_spec());print(parent.now(),digest(common_spec()))
    else:step13(COMMON,response13,dict(spec=common_spec(),new=file_sha(FD13/'index.json')))
