"""Post hoc per-output contrasts. Same target/foil pair, opposite true answer."""
from p4769_stats import *
def main():
    detail={}
    for p,rs in [(M,rr),(R/'calib',read(R/'calib_input.json')['rows'])]:
        a=np.load(p/'scores.npz');y=a['category'][3::4];arms=read(p/'audit.json')['arms']
        v=y[:,0]-y[:,arms.index('off3')]
        u=y[:,0]-y[:,arms.index('ctrl3')]
        lead=a['top'][3::4,:,0]
        hits=np.array([[token in r['target']for token in leaders]for r,leaders in zip(rs,lead)])
        for k,key in enumerate(['primary','transfer']if p==M else ['aligned','reversed']):
            z=detail[key]={}
            for name in LABELS:
                i=np.array([j for j,r in enumerate(rs)if r['mode']=='pair'and r['truth']==name and r['active']==1 and r.get('inv',r['frame'])==k])
                assert len(i)==32
                path=a['top'].reshape(-1,4,len(arms),3)[:,:3,0,0]
                reached=i[(path[i]==[220,16,13]).all(1)]
                byArm={arm:dict(matched=int(hits[i,arms.index(arm)].sum()),onPath=int(hits[reached,arms.index(arm)].sum()),
                            onPathFoil=int(sum(lead[h,arms.index(arm)]in rs[h]['wrong']for h in reached))) for arm in ['clean','off3','ctrl3','union','stageBack']}
                z[name]=dict(n=len(i),onPath=reached.tolist(),observedWords=sorted({rs[h]['word'] for h in reached}),byArm=byArm,rawCleanMinusOff=(a['options'][3::4][i,0]-a['options'][3::4][i,arms.index('off3')]).mean(0).tolist(),meanLoss=float(v[i].mean()),ctrl=float(u[i].mean()),positive=int((v[i].reshape(8,4).mean(1)>0).sum()),
                  hits=int(hits[i,0].sum()),afterOff=int(hits[i,arms.index('off3')].sum()))
    write(R/'classes.json',detail)
    for k,data in detail.items():print(k,[(round(z['meanLoss'],3),z['positive'],z['hits'],z['afterOff'])for z in data.values()])
if __name__=='__main__':main()
