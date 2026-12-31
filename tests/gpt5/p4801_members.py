from p4801_stats import *
def roles():
    d=read(R/'test.json');dic=d['dictionary'];idx=sets(d)['exact']
    ids=[d['receivers'][i]['seq']for i in idx];rows=[]
    with np.load(R/'base/native.npz')as f:
        z=f['z'];w=f['unitW'].reshape(11,5,-1).mean(1)
    score=(w-w.mean(0))*z[:d['train']].mean(0)
    for i in range(z.shape[1]):
        pos=[colors[j]for j,group in enumerate(dic['pos'])if i in group]
        neg=[colors[j]for j,group in enumerate(dic['neg'])if i in group[:8]]
        shared=i in dic['shared']
        if not (pos or neg or shared):continue
        rows.append(dict(layer=36,unit=i,C=shared,P=' '.join(pos),I=' '.join(neg),naturalMean=avg(z[ids,i]),naturalSD=float(z[ids,i].std()),positive=int(sum(z[ids,i]>0)),**dict(zip(colors,score[:,i]))))
    table('membership',rows)
    print(len(rows),sum(bool(x['P']and x['I'])for x in rows))
if __name__=='__main__':roles()
