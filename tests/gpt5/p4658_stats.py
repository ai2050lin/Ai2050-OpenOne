"""Ratios of class means. Object, language and condition rows are not independent."""
from p4658_predict import *
import csv,itertools
objects=read(B/'pairs.json')
size=len(objects)
groups=np.array([a['group'] for a in objects])
both=np.array([a['both'] for a in objects])
novel=np.array([a['novel'] for a in objects])
subsets={'strict':both,'new':both&novel,'all':np.ones(size,bool),'rest':~both}

def intervals(data):
    raw=np.stack([np.stack([np.broadcast_to(x,(size,)) for x in pair])for pair in data.values()])
    out={}
    for name,mask in subsets.items():
        cats=np.unique(groups[mask])
        weights=(groups[None,:]==cats[:,None])&mask[None,:]
        by_class=weights/weights.sum(1,keepdims=True)
        count=len(cats)
        draws=np.random.default_rng(4658).multinomial(count,np.full(count,1/count),size=5000)
        means=np.vstack([np.ones(count),draws])@by_class@raw.reshape(-1,size).T/count
        assert np.min(means[:,1::2])>1.e-18
        ratios=means[:,::2]/means[:,1::2]
        summaries=np.vstack([ratios[0],np.quantile(ratios,[.025,.975],axis=0)]).T
        out[name]=dict(zip(data,summaries.tolist()))
    return out
def stage(tag,step):
    p=B/(tag[0]+str(step))
    for f,h in read(p/'done.json').items():assert sha(p/f)==h,f
    return p
def dump(tag,kind,result,rows):
    write(B/(tag+'_'+kind+'.json'),result)
    with (B/(tag+'_'+kind+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def info(i,j):
    a=objects[i]
    return dict(i=i,name=a['names'][j],alias=a['names'][1-j],neighbor=objects[i^1]['names'][j],
                side=j,group=a['group'],both=a['both'],new=a['novel'],gold=colors[a['gold']])
def rescue(tag):
    p=stage(tag,2)
    forecast=np.load(B/(tag+'_forecast.npy'))
    spec=read(p/'spec.json')
    scores=np.load(p/'y.npy').astype(float)
    result=[];rows=[]
    for j in range(2):
        y=dict(zip(spec,scores[:,j]))
        terms=components(y['erase'],y['native'],y['plus'],y['minus'])
        loss={k:square(center(v-y['native'])) for k,v in y.items()}
        e=loss['erase']
        assert np.min(e)>1e-15
        A=terms[:,1]/e
        cost=terms[:,2]/e
        star=np.clip(A/np.maximum(cost,1e-15),0,1)
        grid=['erase','quarter','half','plus']
        gridloss=np.array([loss[k] for k in grid])
        oracle=gridloss.min(0)
        best=np.array([0,.25,.5,1])[gridloss.argmin(0)]
        stat={'A':(terms[:,1],e),'B':(terms[:,2],e),'star':(star*e,e),'grid':(e-oracle,e),
            'quarter_vs_neg':(loss['negative']-loss['quarter'],e),'erase_MSE':(e,1)}
        for k,v in loss.items():
            stat['R_'+k]=(e-v,e)
            stat['flip_'+k]=((y[k].argmax(-1)!=y['native'].argmax(-1)).astype(float),1)
        for k,theta in zip(methods,forecast[:,j]):
            for m,actual,estimate in zip(['A','B','star'],[A,cost,star],theta.T):
                stat[m+'err_'+k]=(abs(actual-estimate)*e,e)
            dose=theta[:,2]
            stat['dose_'+k]=(dose*e,e)
            stat['sat_'+k]=(((dose==1)|(dose==0)).astype(float),1)
            stat['regret_'+k]=(loss[k]-oracle,e)
            stat['secantGap_'+k]=(abs((e-loss[k])-e*(2*A*dose-cost*dose**2)),e)
        for k in ['mean','form','direct','quarter','E','h4']:
            stat['gain_'+k]=(loss[k]-loss['h8'],e)
            if k!='quarter':
                for m in ['A','B','star']:
                    stat[m+'gain_'+k]=(stat[m+'err_'+k][0]-stat[m+'err_h8'][0],e)
        result.append(intervals(stat))
        for i in range(size):
            row=dict(info(i,j),A=A[i],B=cost[i],star=star[i],bestGrid=best[i])
            for k,theta in zip(methods,forecast[:,j,i]):
                row.update({k+'_'+m:val for m,val in zip(['A','B','dose'],theta)})
            row.update({'loss_'+k:v[i]for k,v in loss.items()})
            rows.append(row)
    dump(tag,'rescue',result,rows)

def paths(tag):
    p=stage(tag,3)
    native=np.load(p/'paths.npz')
    cube=native['cube'].astype(float)
    clamps=native['clamp'].astype(float)
    result=[];rows=[]
    for j in range(2):
        response=center(cube[:,j,:,1]-cube[:,j,:,0])
        delta=response-response[0]
        total=delta[7];den=square(total)
        stat={'mse':(den,1)}
        parts=[]
        for bit,name in [(1,'end'),(2,'other'),(4,'read')]:
            marginal=[]
            for k in range(8):
                if not k&bit:
                    weight=[1/3,1/6,1/3][k.bit_count()]
                    marginal.append(weight*(delta[k|bit]-delta[k]))
            phi=sum(marginal)
            parts.append(phi)
            stat['share_'+name]=((phi*total).mean(-1),den)
            stat['only_'+name]=(den-square(total-delta[bit]),den)
            stat['loss_'+name]=(square(total-delta[7-bit]),den)
        assert np.max(abs(sum(parts)-total))<1.e-9
        stat['add']=(den-square(total-delta[1]-delta[2]-delta[4]),den)
        stat['noRead']=(den-square(total-delta[3]),den)
        stat['readCoupling']=(square(total-delta[3]-delta[4]),den)
        for i,k in enumerate(read(p/'spec.json')):
            # Clamp only the usual frame. Keep the swapped normal frame as its reference.
            effect=center(clamps[i,j]-cube[7,j,:,0])-response[0]
            stat['reverse_'+k]=(den-square(effect),den)
            stat['step_'+k]=(square(effect-total),den)
        stat['vsRandom']=(stat['reverse_clamp'][0]-stat['reverse_random'][0],den)
        result.append(intervals(stat))
        for i in range(size):
            row=info(i,j)
            row.update({k:a[i] for k,(a,b) in stat.items()})
            rows.append(row)
    dump(tag,'paths',result,rows)
if __name__=='__main__':
    check_write(B,128<<20)
    for tag in (sys.argv[2:] or tags):
        {'paths':paths,'rescue':rescue}[sys.argv[1]](tag)
        print(tag,sys.argv[1],time.strftime('%T'))
