"""Same-node verification of receipts and derived results. No model reload or upload."""
from p4500_base import *
import p4500_capture as ac,p4500_projection as pj,p4500_ledger as ledger,p4500_alias as al
import p4500_intervene as badrun,p4500_replay as rp,p4500_reachable as tr
import p4500_neighbors as nb,p4500_consensus as cons
from p4494_verify import bad
import p4473_verify as audit
from p4496_verify import eq,score0,color,restore,difference

def bigrestore():
    result=audit.stage(ac)
    plan,q,s=ac.design()
    need(read(ac.D/'selection.json')==s and s['budget_mib']==192,'storage')
    info=read(ac.D/'runtime.json')
    need(info['plan']==file_sha(ac.ROOT/'plan.json') and info['receipt']==result['receipt'] and
         result['bytes']<192*2**20 and info['reserve_mib']==192,'receipt')
    report,tab,summary=ac.score(q,s,False)
    need(report==read(ac.D/'conclusion.json') and tab==lines(ac.D),'replay')
    src.write_csv(ac.D/'cases.csv',tab);src.write_csv(ac.D/'pairs.csv',summary)
    return result


def norms():
    count=0
    for mod in [pj,tr,ac,ledger]:
        rep=read(mod.D/'conclusion.json')
        cases=lines(mod.D)
        for key,u in rep.items():
            g=[a for a in cases if a['case'].rsplit('_',1)[0]==key]
            need(len(g)==85,'genera')
            den=sum(a['zero']**2 for a in g)
            for k in g[0]:
                if k in ['case','genus','family','zero']:continue
                ref=u['R'][k] if mod==ledger else u[k]['R']
                eq(1-sum(a[k]**2 for a in g)/den,ref[0]);count+=1
            if mod==ledger:
                for tag in ['firstD','firstJ']:
                    r=u[tag]
                    eq(sum(r[k]['proj'][0] for k in ['D','J','residual']),1)
                    eq(sum(r[k]['energy'][0] for k in ['D','J','residual'])+sum(r[k][0] for k in ['D_J','residual_D','residual_J']),1)
                    eq(sum(x['gain'][0] for x in u['four'].values()),sum(r[k]['gain'][0] for k in ['D','J']))
                    count+=3
    return count
def response():
    rep=read(rp.D/'conclusion.json')
    count=0
    for mode,raw in np.load(rp.D/'scores.npz').items():
        v=color(raw);e=v[:,:1]-v
        for j,fr in enumerate(FRAMES):
            b0=e[j*680:(j+1)*680]
            for k,fn in [('question',lambda x:x),('species',lambda x:(x[0::4]-x[2::4],x[1::4]-x[3::4])),('double',difference)]:
                y=np.asarray(fn(b0[:,2]))
                for i,arm in enumerate(rp.TEST[3:],3):
                    eq(score0(y,np.asarray(fn(b0[:,i]))),rep[mode+'_'+fr+'_'+k][arm]['R'][0]);count+=1
    return count
def verify_gallery(q):
    names0=testrows(q)
    pool=gallery.gallery();keys=np.array([names0[i&~4]['gold'] for i in range(N)])
    actual=al.gap(al.truth('native'))
    G=np.load(nb.D/'all.npz');rep=read(nb.D/'conclusion.json')
    for k in ['B11','res23','pure23','late']:
        x=G[k];rank=np.zeros(N);hsame=np.zeros(N);h=np.zeros(N)
        for i,j in enumerate(pool):
            a=names0[i];col=[names0[z] for z in j]
            need(all(u['name']!=a['name'] and u['field']==a['field'] for u in col) and len({u['taxon'] for u in col})==170,'column')
            t=[m for m,u in enumerate(col) if u['taxon']==a['taxon']]
            r=[m for m,u in enumerate(col) if u['genus']==a['genus'] and u['taxon']!=a['taxon']]
            need(len(t)==len(r)==1,'pair')
            wins=x[i]>=x[i,t[0]]-1e-12
            rank[i]=int(wins.sum()==1);hsame[i]=int((wins&(keys[j]==keys[i])).sum()==1)
            h[i]=.5+.5*np.sign(actual[i])*np.sign(x[i,t[0]]-x[i,r[0]])
        eq(hsame.mean(),rep[k]['same']['avg'][0]);eq(rank.mean(),rep[k]['all']['avg'][0])
        for j,fr in enumerate(FRAMES):eq(one99(h,j).mean(),rep[k]['native'][fr]['acc'][0])
    return 4*N
@threadpool_limits.wrap(limits=3)
def reproduce(q):
    n=0
    for mod,fun,path in [(pj,pj.predict,'forecast'),(tr,tr.fit,'forecast'),(nb,nb.matrices,'all')]:
        print(parent.now(),'fit',mod.ROOT.name,flush=True)
        with np.load(mod.D/(path+'.npz')) as a:
            b0=fun(q,lambda *a:None)
            need(set(a.files)==set(b0),'prediction list')
            for k,v in b0.items():
                need(np.allclose(v,a[k],atol=1.e-8,rtol=1.e-7),'method '+k);n+=1
    return n

def main():
    wide.disk(BASE);print(parent.now(),'start',flush=True)
    prior00();z=dict(ledger=restore(ledger),capture=bigrestore())
    z['intervene']=bad(badrun,rp.BAD,'FileNotFoundError')
    for mod in [al,pj,nb,tr,rp,cons]:
        z[mod.ROOT.name]=restore(mod)
    for mod,parents in [(ac,[ledger]),(al,[ledger]),(pj,[ac]),(badrun,[pj]),(nb,[pj,al]),(tr,[pj,al]),(rp,[pj,badrun]),(cons,[nb])]:
        for b0,sha in zip(parents,[mod.PAR,getattr(mod,'SUB',rp.BAD)]):
            v=z[b0.ROOT.name]
            need(sha==v['index'] and v['end']<=z[mod.ROOT.name]['start'],'dependency '+mod.ROOT.name)
    need(z['capture']['end']<=z['intervene']['start'],'gpu')
    q=ledger.design()[1]
    counts=dict(norms=norms(),response=response(),gallery=verify_gallery(q),fits=reproduce(q))
    out=dict(script=file_sha(HERE/'p4500_verify.py'),stages=z,counts=counts,previous=REF00,
        bytes=sum(v['bytes'] for v in z.values()),scope='same host. Intervention failure excluded. Local only, no archive or upload.')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
