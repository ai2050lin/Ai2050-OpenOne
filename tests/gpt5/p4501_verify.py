"""P4501 local same-node replay, independent derivations from primary arrays."""
from p4501_base import *
import p4501_receiver as rc,p4501_cross as cr,p4501_field as field,p4501_source as src1
import p4501_mix as mix,p4501_identity as ident,p4501_joint as joint
import p4473_verify as audit
from p4496_verify import eq,score0,color,restore,difference
def bigrestore():
    result=audit.stage(field)
    plan,q,s=field.design()
    need(read(field.D/'selection.json')==s and s['budget_mib']==field.SIZE,'storage')
    info=read(field.D/'runtime.json')
    need(info['plan']==file_sha(field.ROOT/'plan.json') and info['receipt']==result['receipt'] and
         result['bytes']<field.SIZE*2**20 and info['reserve_mib']==field.SIZE,'receipt')
    report,tab,summary=field.score(q,s,False)
    need(report==read(field.D/'conclusion.json') and tab==lines(field.D),'replay')
    src.write_csv(field.D/'cases.csv',tab);src.write_csv(field.D/'pairs.csv',summary)
    return result



def normchecks():
    count=0
    for mod in [rc,cr]:
        rows=lines(mod.D);r=read(mod.D/'conclusion.json')
        for key,v in r.items():
            if key=='dose' or 'split' in v:continue
            block=[x for x in rows if x['case'].rsplit('_',1)[0]==key]
            need(len(block)==85,'rows')
            for k,b0 in v.items():
                eq(1-sum(x[k]**2 for x in block)/sum(x['zero']**2 for x in block),b0['simple'][0])
                count+=1
    return count
def pairing():
    mats=np.load(ident.D/'cosine.npz');r=read(ident.D/'conclusion.json')
    count=0
    for key,a in mats.items():
        # independently compute assignment and reachability, both directions, without margins
        g=(np.diagonal(a,axis1=1,axis2=2)-np.diagonal(a[:,:,np.arange(170)^1],axis1=1,axis2=2)).reshape(2,85,2).sum(2)
        for k,z in [(key,a),(key+'Adj',2*a-np.sort(a,2)[:,:,-10:].mean(2,keepdims=True)-np.sort(a,1)[:,-10:].mean(1,keepdims=True))]:
            top=np.diagonal(z,axis1=1,axis2=2)
            winners=((z>=top[:,:,None]-1e-12).sum(2)==1)&((z>=top[:,None,:]-1e-12).sum(1)==1)
            need(winners.reshape(2,85,2).all((0,2)).sum()==r[k]['full'],'reciprocal')
            need((g>0).all(0).sum()==r[k]['possible'],'gap')
            count+=2
        if key=='mlp':need((g==0).sum()==0,'no ties')
    return count
def factorial():
    vals=read(cr.D/'conclusion.json');amount=0
    for mode,x in np.load(cr.D/'scores.npz').items():
        z=color(x);v=z[:,:1]-z
        for stem in ['pred','actual','equal']:
            for j,fr in enumerate(FRAMES):
                # For each signal and each receiver independently compute signed contrasts.
                cube=np.zeros((2,2,2,2,85,2,10))
                for rt in [0,1]:
                    for rp0 in [0,1]:
                        for st in [0,1]:
                            for sp0 in [0,1]:
                                src0=(rt^st)+2*(rp0^sp0)
                                col=cr.idx(stem+'_'+cr.S[src0])
                                cube[rt,rp0,st,sp0]=one99(v[:,col],j).reshape(85,2,2,2,10)[:,rp0,rt]
                s0=np.array([1.,-1.]);a=np.ones(2)
                y=sum(cube[t,p,t,p]*s0[t]*s0[p] for t in [0,1] for p in [0,1])
                for label,m in [('RR',[s0,s0,a,a]),('SR',[a,s0,s0,a]),('RS',[s0,a,a,s0]),('SS',[a,a,s0,s0])]:
                    u=np.einsum('i,j,k,l,ijkl...->...',*m,cube)/4
                    t=vals[mode+'_'+stem+'_'+fr]['split'][label]
                    eq(score0(y,u),t['R'][0]);eq((u*y).sum()/(y*y).sum(),t['signed'][0])
                    amount+=2
    return amount
def pooled():
    count=0;rep=read(mix.D/'conclusion.json')
    for mode,raw in np.load(mix.D/'scores.npz').items():
        v=color(raw)
        for j,fr in enumerate(FRAMES):
            e=one99(v,j)
            for group,baseline,arms in [('true','own',['truePart','trueSpecies','trueBoth','partOnly']),
                     ('pred','res23',['predPart','predSpecies','predBoth']),('step','end',['stepM','stepA','roll','mlp','att']),
                     ('early','v',['end','start','fixed','gain','global','ratio','att','mlp'])]:
                base=e[:,mix.idx('start' if group=='step' else 'base')]
                for name,fn in [('question',lambda x:x),('double',difference),('species',lambda x:x[::4]-x[2::4])]:
                    def readarm(k):
                        x=base-e[:,mix.idx(k)]
                        if name=='species':return np.stack([fn(x),fn(x[1:])])
                        return fn(x)
                    y=readarm(baseline)
                    for k in arms:
                        eq(score0(y,readarm(k)),rep[mode+'_'+group+'_'+fr+'_'+name][k]['R'][0]);count+=1
    return count
def check_joint():
    r=read(joint.D/'conclusion.json')
    group=lines(joint.D);n=0
    for key,u in r.items():
        rows=[x for x in group if x['case'].rsplit('_',1)[0]==key]
        need(len(rows)==85,'size')
        for k in ['receiverSpecies','receiverPart','signalPart','signalSpecies']:
            eq(sum(x[k] for x in rows)/sum(x['den'] for x in rows),u[k]['signed'][0])
            n+=1
    return n
@threadpool_limits.wrap(limits=4)
def verify_features(q):
    saved=np.load(ident.D/'cosine.npz')
    done=0
    for k,x in ident.features(q,lambda *a:None):
        v=normframe(x,q)
        for j,arr in enumerate(np.split(v,2)):
            need(np.allclose(arr[::2]@arr[1::2].T,saved[k][j],atol=1e-8),'cosine '+k)
            done+=1
    return done
def main():
    wide.disk(BASE);print(parent.now(),'start',flush=True)
    prior01();z={'receiver':restore(rc),'field':bigrestore()}
    for mod in [cr,src1,ident,joint,mix]:
        z[mod.ROOT.name]=restore(mod)
    for mod,parents in [(cr,[rc]),(src1,[field]),(ident,[field]),(joint,[cr]),(mix,[cr,src1])]:
        for base0,sha in zip(parents,[mod.PAR,getattr(mod,'SUB',None)]):
            a=z[base0.ROOT.name]
            need(sha==a['index'] and a['end']<=z[mod.ROOT.name]['start'],'dependency '+mod.ROOT.name)
    need(z['field']['end']<=z['cross']['start'],'gpu')
    print(parent.now(),'independent reductions',flush=True)
    counts=dict(norms=normchecks(),pairing=pairing(),factorial=factorial(),pooled=pooled(),
                combined=check_joint(),features=verify_features(rc.design()[1]))
    out=dict(script=file_sha(HERE/'p4501_verify.py'),stages=z,counts=counts,previous=REF01,
        bytes=sum(v['bytes'] for v in z.values()),scope='same host, no registration or upload')
    target=BASE/'audit.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit')
    print(parent.now(),counts,out['bytes'],file_sha(target))
if __name__=='__main__':main()
