from p4665_eval import *
def evaluate(tag):
    d=B/(tag[0]+'e')
    for name,h in read(d/'done.json').items():assert sha(d/name)==h
    z=np.load(d/'equal.npz')
    norms=z['norms'].astype(float)
    ids=np.repeat([words[i]['gold']for i,_,_ in panel],2)
    delta=z['scores'][:4].astype(float)-z['clean']
    diff=delta-delta[:,np.arange(len(ids)),ids,None]
    e=np.sqrt((diff*diff).sum(-1)/10)
    def row(vals):
        return [ci(v)for v in vals]
    a,p,f,r=e
    contrasts=dict(identity=p-a,category=f-p,random=r-a)
    n=np.sqrt((norms**2).sum((0,3)))
    raw=read(B/(tag+'_report.json'))
    out=dict(norms=n.mean(-1).tolist(),per_block=np.sqrt((norms**2).sum(-1)).mean(-1).tolist(),
             retained=(np.sqrt((np.min(norms,axis=1)**2).sum((0,2)))/n).mean(-1).tolist(),
             effect=row(e),contrast={k:ci(v)for k,v in contrasts.items()},
             wins={k:int((v.reshape(N,2).mean(1)>0).sum())for k,v in contrasts.items()},
             languages=e.reshape(4,N,2).mean(1).tolist(),checks=read(d/'checks.json'))
    reports=list(csv.DictReader((B/(tag+'_items.csv')).open(encoding='utf-8-sig')))
    with (B/(tag+'_equal.csv')).open('w',encoding='utf-8-sig',newline='')as fp:
        writer=csv.writer(fp)
        writer.writerow(['target','peer','far','lang','alias','peerX','farX','permutation','alias_norm','peerX_norm','farX_norm'])
        for j,rec in enumerate(reports):
            writer.writerow([*[rec[h]for h in ['target','peer_name','far_name','language']],*e[:,j],*n[:,j]])
    write(B/(tag+'_equal.json'),out)
    print(tag,'matched',np.round(out['effect'],4),out['wins'],'contrasts',np.round(list(out['contrast'].values()),4),'norm',out['norms'],'retained',out['retained'],out['checks'])
if __name__=='__main__':evaluate(sys.argv[1])
