"""P4548 post-hoc matched names check. Independent companion index, keeps original five-stage manifest immutable."""
from p4548_base import *
MAIN='6deefb20ef6490776ce04995a2405cc1cfb8826ded40869f754985c5bc484e8c'
def run(d,store):
    X,raw,ix,*_=layout42();m=X['meta']
    z=np.load(D/'joint/local/intervene.npz')
    require(np.array_equal(z['raw'],raw) and np.array_equal(z['ix'],ix),'alignment')
    lut={int(r):j for j,r in enumerate(raw[:2996]) if r<8*413}
    paired=np.array([np.array([lut[p*8+j]for j in range(8)]).reshape(2,2,2) for p in range(413) if all(p*8+j in lut for j in range(8))])
    require(paired.shape==(52,2,2,2),'P4543 overlap')
    ids=ix[paired];subjects=m['subject'][ids];ref=m['gold'][ids]
    for arr in [subjects,ref]:require((arr==arr[:,0:1,0:1]).all(),'same identities and colors')
    require((ref[:,0,0,0]!=ref[:,0,0,1]).all(),'different')
    require((m['register'][ids]==np.arange(2)[None,:,None,None]).all()and(m['order'][ids]==np.arange(2)[None,None,:,None]).all(),'axes')
    f=m['family'][ids[:,0,0,0]];g=m['genus'][ids[:,0,0,0]]
    require((m['genus'][ids]==g[:,None,None,None]).all(),'genus')
    agg=group(f,g)
    _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
    w=1./n[inv]
    meta0=dict(n=len(f),genera=len(set(g)),families=len(set(f)))
    arms=['P','W','V484','Vrest','context484','contextWrongK']
    obs={k:unpack(z[k][paired][:,:,:,:,[ARMS48.index(a)for a in arms]]).astype(float) for k in ('V28','V30')}
    obs.update({k:center(z[k][paired][:,:,:,:,[ARMS48.index(a)for a in arms],:11].astype(float))for k in ('native','read')})
    points=[];pairedRows=[];align=[]
    def sums(a):return sq(a).mean(1)
    def avg(x):return np.average(x,weights=w)
    def cosine(a,b):
        num=(a*b).sum(-1).mean(1)
        t=agg([num,sums(a),sums(b)])
        return t[:,0]/np.sqrt(t[:,1]*t[:,2])
    for mode,q in obs.items():
        for order in [0,1]:
            vs=[]
            for reg in [0,1]:
                p,y,v,r,c,k=q[:,reg,order].transpose(2,0,1,3)
                e=sums(y-p);loss=sums(y-v)
                totals=agg([e,loss])
                rec=dict(**meta0,mode=mode,order=order,reg=reg)
                ratios(rec,agg,R=(e-loss,e),rest=(e-sums(y-r),e),keyGain=(sums(y-k)-sums(y-c),e))
                require(abs(rec['R']-(1-avg(loss)/avg(e)))<1.e-10,'SSE check')
                rec.update(signal=float(np.sqrt(avg(e))),error=float(np.sqrt(avg(loss))))
                if mode=='native':
                    read=obs['read'][:,reg,order]
                    diff=read[:,:,1]-read[:,:,0]-(y-p)
                    rec['precisionDiff']=float(np.sqrt(avg(sums(diff))))
                else:rec['precisionDiff']=''
                points.append(rec);vs.append((totals,y-p,v-p))
            a,b=vs[0][0],vs[1][0]
            rec=dict(**meta0,mode=mode,order=order)
            bounds(rec,'aliasMinusSci',a[:,1]/a[:,0]-b[:,1]/b[:,0])
            bounds(rec,'signalRatio',np.sqrt(b[:,0]/a[:,0]))
            pairedRows.append(rec)
            for reg in [0,1]:
                rec=dict(**meta0,mode=mode,order=order,reg=reg)
                other=q[:,reg,1-order]
                for name,t in [('same',vs[reg][1]),('otherName',vs[1-reg][1]),('otherOrder',other[:,:,1]-other[:,:,0])]:
                    bounds(rec,name,cosine(vs[reg][2],t))
                align.append(rec)
    for name,rows in [('scale',points),('gap',pairedRows),('align',align)]:check41(d,name+'.csv',rows,store)
    pack(d,'matched.npz',dict(ix=ids,raw=raw[paired]),store)
    print(meta0,flush=True)
if __name__=='__main__':
    require(sha(D/'final.json')==MAIN,'main phase')
    desc=dict(posthoc=True,main=MAIN,scope='Old 52 different-color pairs meeting identical alignment for scientific and common names. Paired two directions and orders. Check whether native V484 rescue gap survives matching, and if switch size and precision may contribute. No new model, CPU only <1min, 96MiB disk cap.',
        measures='R, rest, context vs wrong K over W-P SSE, score or head space. Equal-genus RMS L2 signal W-P, V484 error and native vs read W-P difference. Alias minus scientific R and alias/scientific RMS ratio. Pooled signed cosine of V484-P vs W-P for same input, other name, other order. Family bootstrap as P4548, descriptive only. No independent lockbox or claim of semantic invariance. No post-hoc adjustment of main decisions.')
    plan=protocol('paired',desc,[],['joint','scores'])
    plan['code']['paired_p4548.py']=sha(HERE/'paired_p4548.py')
    calc(plan,run)
