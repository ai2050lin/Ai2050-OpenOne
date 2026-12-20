"""P4509 split stage. The two targets for cells are the whole non-9998 MLP effect and the 16-column effect."""
from p4509_split import *
from p4496_verify import eq,score0
S=BASE9/'scores';SD=S/'local'
def endpoints(q):
    y={k:np.load(L/k/'scores.npz') for k in ['cells','source']}
    a=np.load(D/'scores.npz')
    report={};tab=[]
    ref=[r['gold'] for r in testrows(q)]
    ok=jt.rowsets(q)[np.arange(N)%680//8]&(np.arange(N)%8<4)
    names=q['design']['colors']
    for branch,items in [('source',SRC),('cells',CELLS)]:
        modes=['native','tail32']
        top=[y[branch][k][:,:,:11].argmax(-1) for k in modes]
        f,h=top
        for i,row in enumerate(testrows(q)):
            tab.append(dict(case=row['case_id'],noun=row['noun'],branch=branch,stable=bool(ok[i]),reference=names[ref[i]] if ref[i]!=None else '',
                     **{mode+str(j):names[int(w[i,j])] for mode,w in zip(modes,top) for j in range(32)}))
        for target in (['E','T'] if branch=='source' else ['rest','T']):
            version=report[branch+'_'+target]={}
            def endpoints0(s):
                z=y[branch][s][:,:,:11].argmax(-1)
                if target=='T':return z[:,[0,1]]
                if target=='E':return z[:,[0,3]]
                return a[s][:,[14,15],:11].argmax(-1)
            b0,b1=[endpoints0(k) for k in modes]
            agree=(b0==b1).all(1)
            change=agree&np.all([(v[:,0]==w[:,0])&(v[:,0]!=w[:,1]) if target!='rest' else
                     (v[:,0]!=w[:,0])&(v[:,1]!=w[:,1]) for v,w in [(f,b0),(h,b1)]],axis=0)
            if target=='rest':change&=(f[:,:2]==h[:,:2]).all(1)
            version['events']=int(change.sum())
            for j in range(2,32,2 if branch=='cells' else 1):
                if branch=='cells':
                    good=lambda v,w:((v[:,j]==w[:,1])&(v[:,j+1]==w[:,0]) if target!='rest' else
                                     (v[:,j]==w[:,0])&(v[:,j+1]==w[:,1]))
                else:good=lambda v,w:v[:,j]==w[:,1]
                hits=change&good(f,b0)&good(h,b1)
                version[items[j]]=dict(hits=int(hits.sum()),stableChanges=int((ok&(f[:,j]!=f[:,0])).sum()),
                    extra=int(((f[:,0]==f[:,1])&(f[:,j]!=f[:,0])).sum()))
    return report,tab
@threadpool_limits.wrap(limits=3)
def evaluate(q):
    rep={};rows=[];doses=np.load(L/'dose.npz')
    native0=dict(data07(D))
    for mode in ['native','tail32']:
        bytype={name:dict(data07(L/name))[mode] for name in ['source','cells']}
        for space in ['ten','eleven']:
            for j,fr in enumerate(FRAMES):
                ds={k:np.sqrt(one99(doses[mode+'_'+k],j).astype(float).mean(0)) for k in bytype}
                sup=one99(doses[mode+'_support'],j)
                for kind in ['single','double']:
                    def swap(y):return segment(y,j,kind)
                    def matrix(z):return [swap(z[:,i]) for i in range(32)]
                    src0=matrix(bytype['source'][space]);cells=matrix(bytype['cells'][space])
                    rest=matrix(native0[mode][space]);name='_'.join([mode,space,fr,kind]);r=rep[name]={}
                    def compare(key,t,p,c,i,g,branch='source',support=1.,eligible=True):
                        w=fit01(q,t,p,c)
                        eq(score0(t,p),w['R'][0])
                        eq(score0(t,c),w['simple'][0])
                        norm=ds[branch][i]/max(1e-20,ds[branch][g])
                        calibrated=bool(eligible and .95<=norm<=1.05 and support>=.99)
                        passed=bool(calibrated and w['R'][0]>.1 and w['gain'][0]>=.05 and w['gain'][1]>0)
                        strong=bool(passed and w['R'][0]>.5 and w['signed'][1]>.5)
                        w.update(support=float(support),dose=float(norm),calibrated=calibrated,passGate=passed,strong=strong)
                        r[key]=w
                        rows.append(dict(target=name,arm=key,R=w['R'][0],lo=w['R'][1],hi=w['R'][2],ctrl=w['simple'][0],lowGain=w['gain'][1],
                            ratio=norm,support=support,calibrated=calibrated,passed=passed,strong=strong))
                    for dest,tag in [(3,'E'),(1,'T')]:
                        t=src0[dest]-src0[0]
                        for i,c in [(4,6),(5,7)]+[(8+l,20+l) for l in range(6)]+[(26,27),(27,26),(28,29),(29,28)]:
                            compare(tag+'_'+SRC[i],t,src0[i]-src0[0],src0[c]-src0[0],i,c,eligible=i<26)
                        if tag=='E':
                            for i in [*range(14,20),30,31]:
                                compare(tag+'_'+SRC[i],t,src0[3]-src0[i],t*0,i,i,eligible=False)
                    for a,way in enumerate(['copy','restore']):
                        def effect(k):return (cells[k+a]-cells[a])*(1-2*a)
                        tr0=(rest[14+a]-rest[a])*(1-2*a)
                        for tag,t in [('rest',tr0),('k16',effect(4))]:
                            for i,c in [(2,26),(2,28),(6,12),(6,30),(14,20),(16,22),(18,24),(8,12),(10,12)]:
                                support=1.
                                if c>=26:
                                    w=sup[:,(c-26)//2,a,:];sel=w[:,0]>0
                                    support=float((w[sel,1]>0).mean()) if sel.any() else 0.
                                label=tag+'_'+CELLS[i+a]+'_'+CELLS[c].split('_')[0]
                                compare(label,t,effect(i),effect(c),i+a,c+a,'cells',support,i not in [8,10])
    top,table=endpoints(q)
    return dict(tests=rep,top=top),table,rows
def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=['local','verify']);first=a.parse_args().action=='local'
    bind();quota(BASE9)
    plan=dict(parent=file_sha(L/'index.json'),code=file_sha(Path(__file__)),q=digest(design()),scope=SCOPE9,receipt=None)
    ix=read(L/'index.json')
    need(ix['state']=='completed' and ix['files']==inventory() and ix['plan']==plan['q'] and ix['anchors']==check(),'split')
    need(read(D/'index.json')['files']==src.inventory(D) and read(D/'index.json')['plan']==digest(plan9()[0]),'field')
    if first:S.mkdir(exist_ok=True);b.host.freeze(S/'offline_plan.json',plan);SD.mkdir()
    need(read(S/'offline_plan.json')==plan,'plan')
    start=parent.now();result,rows,summary=evaluate(plan9()[1])
    b.host.write(SD,result,rows,summary,first=first)
    if first:save(SD/'index.json',dict(start=start,end=parent.now(),plan=digest(plan),state='completed',files=src.inventory(SD)))
    need(read(SD/'index.json')['files']==src.inventory(SD) and read(SD/'index.json')['plan']==digest(plan),'index')
    print(parent.now(),len(summary),file_sha(SD/'index.json'))
if __name__=='__main__':main()
