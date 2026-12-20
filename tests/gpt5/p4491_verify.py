"""P4491 single-node readback. Independent equations are conditional on the saved raw scores."""
from p4491_base import *
import p4491_joint as joint,p4491_round as rounding,p4491_factor as factor,p4473_verify as audit
def near(a,b0):
    need(np.allclose(a,b0,atol=1e-8,rtol=1e-7),'scalar replay')
def norms(a):return np.square(a).sum()
def rr(a,g):return 1-norms(a-g)/norms(a)
def dot(a,g):return (a*g).sum()/norms(a)
def I(x):
    return np.concatenate([x[::8]-x[4::8]-x[2::8]+x[6::8],x[1::8]-x[5::8]-x[3::8]+x[7::8]],-1)
def col(x):
    z=x[...,:11].astype(float)
    return z-z.sum(-1,keepdims=True)/11
def checkround():
    a=np.load(rounding.D/'scores.npz');r=read(rounding.D/'conclusion.json');n=0
    for i,name in enumerate(FRAMES):
        for left in ['5','20']:
            for key in a.files:
                x=col(a[key][i*680:i*680+680])
                def half(arm):return (x[:,sym.ARMS.index(arm+left+'+')]-x[:,sym.ARMS.index(arm+left+'-')])/2
                for metric,fn in [('record',lambda x:x),('interaction',I)]:
                    gain=rr(fn(half('live')),fn(half('only28')+half('only30')))
                    near(gain,r[name][left][metric][key]['sum_heads'][0]);n+=1
    return n
def checkjoint(q):
    a=np.load(joint.D/'pred.npz')
    r=read(joint.D/'conclusion.json')
    y=col(np.load(effect.D/'scores.npy'));target=y[:,0]-y[:,2]
    n=0
    for i,name in enumerate(FRAMES):
        sl=slice(i*680,i*680+680)
        for k,x in zip(a['modes'],a['pred']):
            near(rr(target[sl],x[sl]),r[k][name]['record']['R'][0])
            near(rr(I(target[sl]),I(x[sl])),r[k][name]['interaction']['R'][0])
            n+=1
    # Check formula against stored V-weighted terms, both directions and form invariance.
    full=np.hstack([actual(l,q) for l in HEAD]);near(full,a['full'])
    for k in ['full','signed','flat']:
        raw=joint.matrix(a[k]);swapped=joint.matrix(a[k][np.arange(TOTAL)^4])
        for x,y in zip(raw,swapped):near(x,y)
        ok=np.ones(170,bool)
        for M in raw:
            for j,row in enumerate(M):
                others=np.arange(170)!=j
                ok[j]&=row[j]>1e-12+max(row[others].max(),M[others,j].max())
        need(int(ok.sum())==r[k]['mutual'],'independent')
    return n

def checkfactor(q):
    r=read(factor.D/'conclusion.json');a=np.load(factor.D/'scores.npz')
    cat=audit.decisions(a['native'],q)
    for j,row in enumerate(lines(factor.D)):
        need(row['case']==q['cases'][DEV+j]['case_id'] and list(cat[j])==[row[k] for k in factor.ARMS],'cases')
    n=0
    for i,name in enumerate(FRAMES):
        sl=slice(i*HOLD,(i+1)*HOLD)
        for mode in a.files:
            x=col(a[mode][sl])
            z=r[name][mode]
            d=x[:,1,None,:]-x
            for k0,k in enumerate(factor.ARMS):
                near(rr(d[:,2],d[:,k0]),z[k]['record'][0])
                near(rr(I(d[:,2]),I(d[:,k0])),z[k]['interaction'][0])
            # Binary set expansion: 1 receiver, 2 mass, 4 within. Split mixed terms equally.
            flower=np.arange(len(x))%8<4
            v={0:d[~flower,2],1:d[flower,5],2:d[~flower,4],3:d[flower,3],
               4:d[~flower,3],5:d[flower,4],6:d[~flower,5],7:d[flower,2]}
            delta={};u=v[7]-v[0]
            for k in range(8):
                delta[k]=v[k]-sum(delta[j] for j in range(k) if (j&k)==j)
            for bit,label in [(1,'receiver'),(2,'mass'),(4,'within')]:
                c=sum(delta[k]/k.bit_count() for k in range(1,8) if k&bit)
                paired=lambda v:v.reshape(85,2,-1)[:,0]-v.reshape(85,2,-1)[:,1]
                near(dot(u,c),z['parts']['species'][label]['projection'][0])
                near(dot(paired(u),paired(c)),z['parts']['interaction'][label]['projection'][0])
                n+=2
    return n,int(cat.size)

import p4491_transfer as transfer
def checktransfer():
    raw=np.load(factor.D/'scores.npz');forecast=np.load(transfer.D/'forecasts.npz')
    r=read(transfer.D/'conclusion.json');n=0
    for mode in raw.files:
        x=col(raw[mode])
        s,t=[x[:,factor.idx(k)]-x[:,2] for k in ['neighborN','aliasN']]
        diff=((s-t)*(s+t)).sum(1)
        for i,frame in enumerate(FRAMES):
            sl=slice(i*680,i*680+680)
            for k,v in forecast.items():
                votes=np.where((np.abs(diff[sl])<1e-12)|(np.abs(v[sl])<1e-12),.5,(diff[sl]*v[sl]>0).astype(float))
                near(votes.mean(),r[frame][mode]['scores'][k][0]);n+=1
    return n
@threadpool_limits.wrap(limits=4)
def main():
    disk(BASE);prior91()
    records={}
    for mod in [joint,rounding,factor,transfer]:
        key=mod.ROOT.name
        records[key]=audit.stage(mod)
        _,q,s=mod.design()
        need(read(mod.D/'selection.json')==s,'settings')
        rep,table,pairs=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and table==lines(mod.D),'report '+key)
        src.write_csv(mod.D/'cases.csv',table)
        src.write_csv(mod.D/'pairs.csv',pairs)
    need(records['round']['end']<records['factor']['start'] and records['joint']['index']==factor.PAR and
         records['factor']['plan']==transfer.PLAN and records['factor']['index']==read(transfer.D/'source.json')['factor'],'sequence')
    counts=dict(joint=checkjoint(q),rounding=checkround(),transfer=checktransfer())
    counts['factor'],counts['decisions']=checkfactor(q)
    out=dict(stages=records,previous=REF91,script=file_sha(HERE/'p4491_verify.py'),counts=counts,
             bytes=sum(d['bytes'] for d in records.values()),scope='same-node local, no central registration')
    path=BASE/'audit.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'audit drift')
    print(parent.now(),counts,out['bytes'],file_sha(path))
if __name__=='__main__':main()
