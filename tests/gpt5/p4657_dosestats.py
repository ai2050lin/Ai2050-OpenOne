from p4657_doseplan import *
def dose(tg):
    c=B/(tg[0]+'3');d=B/(tg[0]+'4')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    z=np.load(c/'scores.npy').astype(float)
    preds=np.load(B/(tg+'_dosepred.npy'))
    y=np.load(d/'scores.npy').astype(float)
    e=sq(cen(z[read(c/'spec.json').index('pairErase')]-z[0]))
    gain=e-sq(cen(y-z[0]))
    out={}
    for j in [0,1]:
        v={}
        for i,a in enumerate(grid):
            for k,r in [('R',gain[i]),('pred',preds[i]),('delta',gain[i]-preds[i])]:
                v[k+str(a)]=(r[j],e[j])
        v['vsNeg']=(gain[2,j]-gain[1,j],e[j])
        v['own']=(gain[4,j],e[j])
        for p in panels:
            for label,mask in [('all',pop==p),('both',(pop==p)&ok(y2('qwen'))&ok(y2('glm')))]:
                out[f'{p}_{j}_{label}']=estimate(boot(mask),v)
    write(B/(tg+'_dose.json'),out)
if __name__=='__main__':
    for tg in sys.argv[1:]or tags:dose(tg)
