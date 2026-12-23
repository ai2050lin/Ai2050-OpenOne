"""Score individual cuts and K/V donor effects in paired raw scores."""
from p4560_measure import *
def run(d,store):
    data=field('edge');k=field('kernel')
    arms=read(D/'edge/offline_plan.json')['design']['arms'];raw=data['score']
    subjects=bank()[0];a,b=k['u'][data['use']],k['v'][data['use']]
    entries=[subjects[i]for i in a]
    keep=np.ones(len(a),bool);take=data['take']
    clean=k['plain'][data['use']]
    z=center(raw[...,:11].astype(float))
    base=center(baseline()[take.ravel(),1,:11].astype(float)).reshape(-1,2,2,2,11)
    y=classify(raw[...,:11]);truth=np.array([v['gold']for v in entries])[:,None,None,None]
    results=[];behavior=[];cases=[];energy=[];heads=[]
    power=data['energy'].astype(float);mass=data['head'].astype(float)
    for j,arm in enumerate(arms):
        hit=y[...,j]==truth
        behavior.append(dict(arm=arm,correct=int(hit.sum()),total=hit.size,pairs=int(hit.all((1,2,3)).sum()),n=len(a)))
        for q,(u,v)in enumerate(zip(a,b)):
            if subjects[u]['code']=='CRNI'or subjects[v]['code']=='CRNI':
                cases.append(dict(a=subjects[u]['code'],b=subjects[v]['code'],arm=arm,top=y[q,...,j].tolist()))
    for block in range(4):
        for j,arm in enumerate(arms[5:]):
            energy.append(dict(block=block,arm=arm,mean=power[block,:,:,j].mean()))
            if j>=6:continue
            amount=mass[block,:,:,j].sum((0,1))
            for unit,num in enumerate(amount):
                heads.append(dict(block=block,arm=arm,head=unit,ss=num,share=num/amount.sum()if amount.sum()else ''))
    for sample,mask in [('perfect',keep),('clean',clean)]:
        for meta,i,agg in records(entries,mask):
            for form,sl in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                def diff(x,kind):
                    y=x[i,:,sl]
                    if kind=='context':return np.diff(y,axis=3)
                    v=y[:,0:1]-y[:,1:2]
                    return v if kind=='peer'else np.diff(v,axis=3)
                for kind in ['peer','context','interaction']:
                    x=diff(z,kind);f=x[...,0:1,:]
                    def mean(v):return v.mean((1,2,3)).T
                    def ss(x):return mean(sq(x))
                    den=ss(diff(base,kind)-f[...,0,:])
                    harm=ss(x-f);swap=ss(x+f);orig=ss(f)[0];proj=mean(((f-x)*f).sum(-1))
                    for j,arm in enumerate(arms):
                        row=add(dict(**meta,sample=sample,form=form,kind=kind,arm=arm),agg,dict(err=harm[j]),
                            dict(G=(den-harm[j],den),projection=(proj[j],2*orig),flip=(4*orig-swap[j],4*orig),remain=(ss(x)[j],orig),
                                VoverK=(swap[5]-swap[6],4*orig),doseVoverK=(swap[11]-swap[12],4*orig),
                                focusVoverK=(swap[8]-swap[9],4*orig),d01=(harm[1]-harm[2],den),d02=(harm[1]-harm[3],den),d03=(harm[1]-harm[4],den)))
                        results.append(row)
    report(d,store,dict(paths=results,behavior=behavior,cases=cases,energy=energy,heads=heads))
if __name__=='__main__':
    calc(protocol('edgecheck',dict(SPEC,method='edge protocol. D=paired species, H=within species context, interaction=both. G toward F, relative to E. Flip = relative recovery of opposite (-D or -H) compared with unmodified F, projection = normalized displacement along opposite, 0.5 permits collapse. Only interpret donor matched to relevant contrast. Heads purely descriptive. d01 etc compare damage from B0 to B1 etc.'),['edgecheck','measure'],['edge','kernel']),run)
