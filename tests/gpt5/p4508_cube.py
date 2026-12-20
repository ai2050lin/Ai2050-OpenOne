"""P4508 supplementary analysis of an already acquired factorial, with no refitting."""
from p4508_local import *
from itertools import permutations
from datetime import datetime
TARGET=OUT/'cube'
ORDER=[0,4,10,12,13,11,5,1]
TERMS=['unit','rest','residual']
def design():
    return dict(phase=4508,runner=file_sha(Path(__file__)),engine=file_sha(HERE/'p4508_local.py'),
        scope=SCOPE,origin=file_sha(probe.ROOT/'offline_plan.json'),receipt=None,
        question='When the two heads are clamped, does the terminal stream entering the B34 MLP carry the color contrast even if all B34 MLP products are held fixed?',
        added='P4507 scores the single product and the others. It lacks an explicit factorial attribution to the B34 post-attention residual. P4491 used different factors. No additional GPU call.',
        arm_ids=ORDER,bits=TERMS,
        alternative='Other B34 products, white-only bias, interactions with the input, donor context or rounding. Changes already inside the residual may reflect many earlier heads and MLPs.',
        rule='Exposed grid. Primary: ten centered colors, natural terminal. Shapley signed projection lower>.50 and both first and last R>.50, separately for each frame, single and double, native and tail32. No pooled pass. Peer terminal and white/eleven descriptive. All orders and their ranges; no interpretation as physical shares. Family bootstrap n=4000 seed=4475.',
        sensitivity='Also report identity of top changes in both precisions and endpoint directions, and unstable responses, on original and 21-pair flower subset. Exploratory, no new controls, no generalization claim.',
        resources='CPU 180s 16 MiB, reuse P4508 probe. Stop on endpoint or efficiency mismatch.')
def cube(x):
    # x is [record, eight factorial states, color]. Integers specify donor bits.
    delta=x[:,7]-x[:,0]
    diffs=[[] for _ in TERMS]
    for order in permutations(range(3)):
        mask=0
        for j in order:
            add=mask|(1<<j)
            diffs[j].append(x[:,add]-x[:,mask]);mask=add
    effect=np.stack([np.mean(g,axis=0) for g in diffs],axis=1)
    need(np.allclose(effect.sum(1),delta,rtol=1e-9,atol=1e-9),'Shapley closure')
    return delta,diffs,effect
def reduce(q,x,j,kind):
    y=segment(x,j,kind).reshape(85,-1,8,x.shape[-1])
    # Collapse pairs and directions only inside each genus.
    t,v,m=cube(y.reshape(-1,8,y.shape[-1]))
    den=(flat(t)**2).sum(1)
    def dot(a,b):return (flat(a)*flat(b)).sum(1)
    def r(a):return ratio(den-dot(t-a,t-a),den,fam(q))
    def project(a):return ratio(dot(a,t),den,fam(q))
    report={}
    for k,name in enumerate(TERMS):
        flag=1<<k
        first=y[:,:,flag]-y[:,:,0];last=y[:,:,7]-y[:,:,7^flag]
        first=first.reshape(t.shape);last=last.reshape(t.shape)
        span=[float((a*t).sum()/den.sum()) for a in v[k]]
        w=project(m[:,k]);f=r(first);l=r(last)
        report[name]=dict(signed=w,first=f,last=l,order_range=[min(span),max(span)],
            interactionRMS=float(np.linalg.norm(first-last)/np.linalg.norm(t)),
            strong=bool(w[1]>.50 and f[0]>.50 and l[0]>.50))
    need(abs(sum(z['signed'][0] for z in report.values())-1)<1e-8,'projection closure')
    return report
def top(q,raw):
    stable=jt.rowsets(q)[np.arange(N)%680//8]&(np.arange(N)%8<4)
    need(stable.sum()==168,'stable reference')
    out={};table=[];colors=q['design']['colors']
    for ctx,a in [('original',0),('peerE',16)]:
        w=[raw[s][:,np.array(ORDER)+a,:11].argmax(-1) for s in ['native','tail32']]
        same=(w[0][:,0]==w[1][:,0])&(w[0][:,7]==w[1][:,7])
        changed=(w[0][:,0]!=w[0][:,7])&same
        white=(w[0][:,0]==9)|(w[0][:,7]==9)
        hit={}
        for i,k in enumerate(TERMS):
            bit=1<<i
            hit[k]=np.logical_and.reduce([(u[:,bit]==u[:,7])&(u[:,7^bit]==u[:,0]) for u in w])
        out[ctx]={}
        for sub,sel in [('all',np.ones(N,bool)),('stableFlower',stable),('nonwhite',~white)]:
            mask=sel&changed
            out[ctx][sub]=dict(n=int(sel.sum()),bothEndpoints=int((same&sel).sum()),changes=int(mask.sum()),
                crossPrecisionBoth={k:int((v&mask).sum()) for k,v in hit.items()})
        for i,row in enumerate(testrows(q)):
            table.append(dict(case=row['case_id'],noun=row['noun'],context=ctx,stableFlower=bool(stable[i]),
                repeatedChange=bool(changed[i]),**{k:bool(v[i]&changed[i]) for k,v in hit.items()},
                **{mode+str(u):colors[int(ww[i,b])] for mode,ww in zip(['bf','fp'],w) for b,u in enumerate(ORDER)}))
    return out,table
def execute_cube(q):
    report={};rows=[]
    for mode,fields in data07(probe.D):
        for space,v in fields.items():
            for ctx,a in [('original',0),('peerE',16)]:
                grid=v[:,np.asarray(ORDER)+a].astype(float)
                for j,fr in enumerate(FRAMES):
                    for label in ['single','double']:
                        key='_'.join([mode,space,ctx,fr,label])
                        z=reduce(q,grid,j,label);report[key]=z
                        for k,r in z.items():
                            rows.append(dict(target=key,term=k,signed=r['signed'][0],lo=r['signed'][1],hi=r['signed'][2],
                                Rfirst=r['first'][0],Rlast=r['last'][0],minimum=r['order_range'][0],maximum=r['order_range'][1],
                                interactionRMS=r['interactionRMS'],strong=r['strong']))
    with np.load(probe.D/'scores.npz') as raw:counts,cases=top(q,raw)
    return dict(tests=report,top=counts),cases,rows
def independent(q,rep):
    # Derive each half of the endpoint contrasts and all Shapley weights by subset size.
    n=0;raw=np.load(probe.D/'scores.npz')
    for mode in ('native','tail32'):
        a=raw[mode][:,:,:11].astype(float)
        for ctx,offset in [('original',0),('peerE',16)]:
            grid=a[:,np.array([0,4,10,12,13,11,5,1])+offset]
            for key,y in [('eleven',grid-grid.mean(-1,keepdims=True)),('ten',verify.color(grid)),
                          ('white',grid[...,9:10]-np.delete(grid,9,axis=2).mean(-1,keepdims=True))]:
                for j,fr in enumerate(FRAMES):
                    for tag,x in verify.split(y,j):
                        data=rep['tests']['_'.join([mode,key,ctx,fr,tag])]
                        t=x[...,7,:]-x[...,0,:]
                        for k,bit in zip(TERMS,[1,2,4]):
                            u,v=[j for j in (1,2,4) if j!=bit]
                            first=x[...,bit,:]-x[...,0,:];last=x[...,7,:]-x[...,7-bit,:]
                            phi=(2*(first+last)+x[...,bit+u,:]-x[...,u,:]+x[...,bit+v,:]-x[...,v,:])/6
                            verify.eq(data[k]['signed'][0],(t*phi).sum()/(t*t).sum())
                            verify.eq(data[k]['first'][0],verify.score0(t,first))
                            verify.eq(data[k]['last'][0],verify.score0(t,last));n+=3
    return n
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['freeze','run','verify'])
    action=arg.parse_args().action;bind();budget07(TARGET)
    protocol0=design()
    if action=='freeze':
        TARGET.mkdir(exist_ok=True);b.host.freeze(TARGET/'offline_plan.json',protocol0)
        print(parent.now(),'frozen supplemental',digest(protocol0))
    else:
        need(protocol0==read(TARGET/'offline_plan.json'),'plan drift')
        start=parent.now();print(start,'check input',flush=True)
        ix=file_sha(probe.D/'index.json');check07(probe,ix)
        plan,q,_,_=protocol(probe);need(digest(plan)==read(probe.D/'index.json')['plan'],'origin')
        result,cases,table=execute_cube(q);checks=independent(q,result)
        d=TARGET/'local'
        if action=='run':
            d.mkdir();b.host.write(d,result,cases,table,first=True)
            save(d/'index.json',dict(start=start,end=parent.now(),state='completed',origin=ix,checks=checks,
                plan=digest(protocol0),files=src.inventory(d)))
        z=read(d/'index.json')
        need(z['files']==src.inventory(d) and z['origin']==ix and z['checks']==checks and z['plan']==digest(protocol0),'cube inventory')
        need(result==read(d/'conclusion.json') and lines(d)==cases,'numerics')
        src.write_csv(d/'pairs.csv',table)
        print(parent.now(),'verified',checks,file_sha(d/'index.json'),flush=True)
