from p4590_compare import *
def dose():
    d=verify90('dose1');p=jsonread(d.parent/'offline_plan.json')['design']
    check(D/'dose_seal.json',p['plan']);s=jsonread(D/'dose_seal.json')
    need(s['time']<jsonread(d/'index.json')['start'],'seal')
    for k,v in s['files'].items():check(D/k,v)
    z=np.load(d/'scores.npz');y=z['y'].astype(float)
    need(np.array_equal(z['idx'],sl) and z['factors'].tolist()==[1.,0.,.5,1.5],'rows')
    truth=cent(y[1:]-y[0]);pr=np.load(D/'dose_pred.npz')
    w=weights9(fam9)
    def loss(v):return ((v-truth)**2).reshape(3,N,-1).mean(2)
    baselines=['zero','form','last','bag','scaled']
    errs={k:loss(pr[k])for k in pr.files};out={}
    j=ix9['SAEL6']*2
    for i,c in enumerate(z['factors'][1:]):
        b0=np.stack([w@errs[k][i] for k in baselines])
        best=b0.min(0)
        case=y[i+1].argmax(-1)
        moved=y[0].argmax(-1)!=case
        stat=dict(changed=int(moved.sum()),best=baselines[b0[:,0].argmin()],actual=[HUES[t]for t in case[j:j+2]],redPurple=(truth[i,j:j+2,8]-truth[i,j:j+2,7]).tolist(),models={})
        for key,v in errs.items():
            est=pr[key][i]
            pred=(y[0]+est).argmax(-1);correct=pred==case
            stat['models'][key]=dict(gain=ci(1-(w@v[i])/best),vsZero=ci(1-(w@v[i])/b0[0]),correct=int(correct.sum()),recover=int((correct&moved).sum()),mislead=int((~correct&~moved).sum()),redPurple=(est[j:j+2,8]-est[j:j+2,7]).tolist())
        out[str(c)]=stat
        print(c,stat['best'],stat['changed'],stat['actual'],{k:np.round(v['gain'],3).tolist()for k,v in stat['models'].items()if k in ('20','26','32','embedding','observed')},stat['models']['26'])
    save(D/'dose.json',out)
if __name__=='__main__':dose()
