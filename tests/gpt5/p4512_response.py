"""Joint replay, complement and other-family controls."""
from p4512_joint import *
SR=BASE12/'response'
def scorejoint(q,log):
    checkjoint(q);draw=draw12(q);ok=jt.rowsets(q);need(ok.sum()==21,'stable')
    rows=[];cases=[];report={};ds={};diag={};dose={}
    for l in [25,26]:
        dose[l]=np.load(JD/f'b{l}.npz')['dose'].reshape(2,85,2,4,8).astype(float)
    for h,(key,j,a,space,whole,w) in enumerate(panels(JD)):
        ds[key]={};reg=report[key]={}
        t=w[:,:,3]-w[:,:,1]
        z={k:w[:,:,i]-w[:,:,1] for i,k in enumerate(CONDITIONS)}
        for l in [25,26]:
            raw=dose[l][j,:,a]
            rms=np.sqrt((raw**2).mean((0,1)))
            ds[key][str(l)]=(rms[4:]/rms[:4]).tolist()
        def run(label,k,c,target=t,match=True):
            v=trial12(draw,target,z[k],z[c],match)
            if space=='ten':
                v['stable']=float(score0(target[ok],z[k][ok]))
                v['names']=[float(score0(target[:,i::2],z[k][:,i::2])) for i in range(2)]
                v['betterGenera']=int((norm(target-z[k])<norm(target-z[c])).sum())
            reg[label]=v;rows.append(simple12(key,2526,label,v))
        run('out5_shift','out5','shift5')
        run('out5_raw','out5','raw5')
        for k in SUB:
            run(k,k,k+'_rest',match=k!='out5' or reg['out5_shift']['passed'])
            run(k+'_rest',k+'_rest',k)
        for i,k in enumerate(AVG[:4]):
            run(k,k,AVG[i+4],match=all(.95<=w0[i]<=1.05 for w0 in ds[key].values()))
        for i in [0,2]:run('match'+str(i),AVG[j+i],AVG[1-j+i])
        # Whole part prediction from a terminal swap plus two selective reads.
        for k in ['E25','E27','out5','out2','V','PV','PV36','card','profile']:
            x=z[k]-z['free'];v=trial12(draw,whole,x,-z['free'])
            rows.append(simple12(key,2526,'whole_'+k,v));reg['whole_'+k]=v
        if space=='ten':
            errors={k:norm(t-pred) for k,pred in z.items()}
            for ix,fam0 in enumerate(fam(q)):
                cases.append(dict(case=key+'_'+str(ix),family=fam0,stable=bool(ok[ix]),den=norm(t)[ix],whole=norm(whole)[ix],
                    **{k:v[ix] for k,v in errors.items()}))
        if h%8==7:log(key,h+1,64)
    return dict(panels=report,doses=ds,source=file_sha(JD/'index.json')),cases,rows
if __name__=='__main__':stage12(SR,scorejoint,dict(input=file_sha(JD/'index.json'),criteria='As in joint. Report descriptive subset of 21 same-color baseline-correct flower genera, separate name types, and whole effect with E25 vs no extra read. No gold for fruit.'))
