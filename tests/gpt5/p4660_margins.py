"""Full per-target decomposition in the original winner's ten signed margins."""
from p4660_metrics import *

def export(tag):
    items=read(B/'pairs.json')
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    pred=np.load(B/(tag+'_prediction.npz'))
    base,D,_,_=measurements(tag,True)
    names=['English','Chinese']
    rows=[]
    for j in [0,1]:
        first,runner=rivals(base[j,:,0])
        for i in np.flatnonzero(complete):
            target=items[i]
            for g,label in enumerate(roles):
                b=refs[j,i,g]
                m=D[j,i,g]
                winner,second=rivals(base[j,i,0]+m[2,0])
                rank2=pred['rank2'][j,i,g,2,2]
                for opponent,color in enumerate(colors):
                    if opponent==first[i]:continue
                    def gap(v):return v[...,first[i]]-v[...,opponent]
                    k,v,joint=gap(m[:,2])
                    ik,iv,iboth=gap(m[:,0])
                    rows.append(dict(index=i,group=target['group'],fresh=target['fresh'],distinct=target['distinct'],
                        side=names[j],target=target['names'][j],probe=target['names'][1-j],
                        anchor=items[i^1]['names'][j],donor=items[b]['names'][j],role=label,
                        first=colors[first[i]],competitor=color,old_runner=colors[runner[i]],
                        new_first=colors[winner],new_runner=colors[second],
                        margin_before=gap(base[j,i,0]),native_K=ik,native_V=iv,native_joint=iboth,
                        native_interaction=iboth-ik-iv,erase_gap=gap(base[j,i,1]),step_original=gap(base[j,i,2]),
                        change_K=k,change_V=v,change_joint=joint,interaction=joint-k-v,
                        forecast_change_rank2=gap(rank2),forecast_change_full=gap(pred['h8'][j,i,g,2,2])))
    with (B/(tag+'_margins.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert len(rows)==int(complete.sum())*60
    print(tag,len(rows))

def sensitivity(tag):
    items=read(B/'pairs.json')
    refs=np.load(B/'test_refs.npy')
    complete=(refs>=0).all((0,2))
    base,D,jac,_=measurements(tag,True)
    pred=np.load(B/(tag+'_prediction.npz'))
    result=[]
    for j in [0,1]:
        stats={}
        for g,label in enumerate(roles):
            part=D[j,:,g,:,2]
            source=base[j,:,2]
            target=part[:,2]
            # Oracle projection. Any signed scalar change along the actual initial response is allowed.
            aligned=units(source)
            parallel=(aligned*target).sum(-1,keepdims=True)*aligned
            stats[label+'_irreducibleScalar']=(squared(target-parallel),squared(target))
            stats[label+'_parallel']=(squared(parallel),squared(target))
            for k,path in enumerate(['K','V']):
                u=part[:,k]
                stats[label+'_only'+path]=(squared(target)-squared(target-u),squared(target))
            # Bound using true per-example coefficients on old output directions.
            U=pred['subspace'][j,g,2,2]
            stats[label+'_bestRank2']=(squared(target@U[:,:2]),squared(target))
        # Same and different donor contrast on exactly the same question and input probe.
        real=D[j,:,2,2,2]-D[j,:,1,2,2]
        for method in methods:
            dh=pred[method][j,:,:,2,2]
            err=real-(dh[:,2]-dh[:,1])
            stats['diff_'+method]=(squared(real)-squared(err),squared(real))
        good=np.array([all(items[k]['both']for k in ref)for ref in refs[j]])
        # Within-target energy-normalised directions eliminate leverage of high-amplitude targets.
        X=jac[1,j]-jac[0,j]
        energy_all=squared(X)
        eig=np.linalg.svd(X,compute_uv=False)**2
        local=eig[:,:2].sum(1)/66
        stats['local_equal']=(local/np.maximum(energy_all,1e-20),1)
        stats['nonzero']=(energy_all>1e-15,1)
        result.append(summarize(items,complete&good,stats))
    write(B/(tag+'_sensitivity.json'),result)

if __name__=='__main__':
    check_write(B,128<<20)
    with threadpool_limits(limits=4):
        for tag in sys.argv[1:]or tags:
            export(tag)
            sensitivity(tag)
