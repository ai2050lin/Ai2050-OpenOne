"""Same-machine provenance checks, independent contrast and retrieval reductions."""
from p4498_base import *
import p4498_signed as sg,p4498_dose as dose,p4498_retrieval as ret,p4498_collisions as co
import p4498_aligned as ag,p4498_bridge as failed,p4498_token as tk
import p4473_verify as audit,p4494_verify as av
from p4496_verify import eq,panels,color,score0,restore
def bigrestore():
    result=audit.stage(sg)
    plan,q,s=sg.design()
    need(read(sg.D/'selection.json')==s and s['budget_mib']==192,'storage')
    info=read(sg.D/'runtime.json')
    need(info['plan']==file_sha(sg.ROOT/'plan.json') and info['receipt']==result['receipt'] and
         result['bytes']<192*2**20 and info['reserve_mib']==192,'receipt')
    report,tab,summary=sg.score(q,s,False)
    need(report==read(sg.D/'conclusion.json') and tab==lines(sg.D),'replay')
    src.write_csv(sg.D/'cases.csv',tab);src.write_csv(sg.D/'pairs.csv',summary)
    return result
def native():
    v=np.concatenate([np.load(dose.D/f'd{l}.npy') for l in (28,30)],axis=-1).astype(float)
    modes=dict(V=v,native=color(np.load(dose.D/'scores.npy')[:,2:]),
            tail32=color(np.load(dose.D/'precision.npz')['tail32'][:,2:]))
    report=read(dose.D/'conclusion.json')
    count=0
    for mode,x in modes.items():
        for fr,k,fn in panels():
            y=fn(x[:,0]-x[:,1])
            for name,a,b0 in [('rawCut',2,3),('rawBack',4,5),('cut',6,7),('restore',10,11)]:
                r=report[mode][fr][k][name]
                def get(j):
                    d=x[:,0]-x[:,j] if name in ['rawCut','cut'] else x[:,j]-x[:,1]
                    return score0(y,fn(d))
                eq([get(a),get(b0),get(a)-get(b0)],[r['R'][0],r['simple'][0],r['gain'][0]])
                if name in ('cut','restore'):
                    eq(get(a+2),r['roll']['simple'][0]);count+=1
                count+=3
    z=np.load(dose.D/'matching.npz')
    for j,fr in enumerate(FRAMES):
        m=z['amount'][z['token'][:,0]//340==j].astype(float)
        eq(np.sqrt((m[:,:,2]**2).sum(0)/(m[:,:,0]**2).sum(0)),report['dose']['detail'][fr]['ratios'])
        count+=8
    return count
def identity():
    count=0
    for stage in [sg,ret]:
        rows=lines(stage.D);r=read(stage.D/'conclusion.json')
        items=r if stage==sg else r['dyad']
        for name,rec0 in items.items():
            if name in ('cohorts','top'):continue
            key=name if stage==sg else 'margin_'+name
            m=np.array([v[key] for v in rows]).reshape(2,85,4)
            eq((m.min((0,2))>0).sum(),rec0['strict']);count+=1
            for j,fr in enumerate(FRAMES):
                eq(np.mean((m[j]>0)+.5*(m[j]==0)),rec0[fr]['acc'][0])
                a=m[j].sum(1)
                eq(np.sum((a>0)+.5*(a==0)),rec0[fr]['assignment']);count+=2
    table=lines(co.D);r=read(co.D/'conclusion.json')
    for k,v in r.items():
        data=[x for x in table if x['method']==k]
        hits=np.array([x['assignedRight'] for x in data]).reshape(2,2,85,2)
        eq(hits.all((0,1,3)).sum(),v['strict']);count+=1
        for j,fr in enumerate(FRAMES):
            for i,t in enumerate(['taxon','common']):
                a=data[340*j+170*i:340*j+170*(i+1)]
                eq([sum(x[f] for x in a) for f in ['hit','genus','both','assignedRight']],
                   [v[fr][t][p] for p in ['top','genus','bothTop','assigned']]);count+=4
    return count

import p4498_read as rd
def estimates(q):
    count=0
    pred=dict(np.load(ag.D/'prediction.npz'))
    n,tok,f,y=tk.inputs(q)
    estimates0=dict(np.load(tk.D/'token.npz'))
    reps=[read(mod.D/'conclusion.json') for mod in [ag,tk,rd]]
    for j,fr in enumerate(FRAMES):
        for mode in ['V','head','color']:
            for met in ['single'] if mode=='V' else ['single','interaction']:
                def contrast(z):return z[j] if met=='single' else z[j,:,:,0]-z[j,:,:,1]
                tag=mode+'_'+fr+'_'+met
                truth=contrast(pred[mode])
                for key,value in reps[0][tag].items():
                    if key=='alias':continue
                    p=contrast(pred[mode+'_'+key].astype(float))
                    need(abs(score0(truth,p)-value['R'][0])<3e-6,'prediction '+tag+key)
                    count+=1
                if mode=='V':
                    for key,vec in estimates0.items():
                        means=np.array([s.mean(0,dtype=float) for s in np.split(vec,n.cumsum()[:-1])])
                        z=(means[::4]-means[2::4],means[1::4]-means[3::4])
                        diff=np.stack(z,axis=1).reshape(2,85,2,-1)
                        eq(score0(truth,diff[j]),reps[1][tag][key]['R'][0]);count+=1
    for mod,rep in zip([ag,tk,rd],reps):
        rows=lines(mod.D)
        for tag,tab in rep.items():
            block=[a for a in rows if a['case'].rsplit('_',1)[0]==tag]
            need(len(block)==85,'genera')
            den=sum(a['zero']**2 for a in block)
            for k in block[0]:
                if k in ('case','genus','family','zero'):continue
                key=k+('_own' if mod==tk and not tag.startswith('V_') else '')
                eq(1.-sum(a[k]**2 for a in block)/den,tab[key]['R'][0]);count+=1
    data=dict(np.load(rd.D/'selectors.npz'))
    parts=rd.compose(q,data);dev={l:packet(l,q)[3][DEV:] for l in HEAD}
    for key in ['product','embed','down','unsigned']:
        off=0
        for i,length in enumerate(n):
            a=i//4*8+i%4
            for h,l in enumerate(HEAD):
                sl=slice(128*h,128*(h+1))
                v=estimates0[key][off:off+length,sl].astype(float)
                for j in (0,1):
                    weights=data['w_'+key][i,j,h,:length]
                    mass=data['m_'+key][i,j,h]
                    r=a+4*j
                    T=dev[l][r,:length]
                    need(np.allclose((mass*weights)@(v-T),parts[key][r,sl],rtol=1e-7,atol=1e-9),'V mix')
                    count+=1
            off+=length
    return count
def main():
    wide.disk(BASE);rd.prior();co.prior();dose.prior()
    stages=dict(bridge=av.bad(failed,ag.BAD,'baseline'),signed=bigrestore())
    for m in [dose,ret,ag,co,tk,rd]:
        print(parent.now(),'replay',m.ROOT.name,flush=True)
        stages[m.ROOT.name]=restore(m)
    for p,m in [(sg,ret),(sg,failed),(sg,ag),(ret,co),(ag,tk),(tk,rd)]:
        a,c=stages[p.ROOT.name],stages[m.ROOT.name]
        need(a['end']<=c['start'] and a['index']==m.PAR,'parent')
    need(stages['signed']['end']<=stages['dose']['start'] and stages['bridge']['end']<=stages['aligned']['start'],'order')
    with threadpool_limits(limits=2):
        counts=dict(native=native(),identity=identity(),estimates=estimates(rd.design()[1]))
    out=dict(script=file_sha(HERE/'p4498_verify.py'),stages=stages,counts=counts,previous=REF98,
        bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload',
        failed_steps=dict(bridge='Already excluded development rows, sliced again. Use aligned, full parity.'))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
