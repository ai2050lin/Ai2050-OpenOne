"""Same-host plan, byte and table verification plus direct reductions from saved rows."""
from p4504_base import *
import p4504_risk as rk,p4504_routes as rt,p4504_identity as ia,p4504_dose as stop,p4504_fixed as ds
import p4504_suffix as sx,p4504_endpoint as ep
from p4496_verify import restore,eq,color,score0
from p4494_verify import bad

def riskcheck():
    rows=lines(rk.D)
    need(len(rows)==N,'risk')
    z=read(rk.D/'conclusion.json');n=0
    for part,flag in [('all','bad'),('repeat','repeat')]:
        a=np.zeros((2,2),int)
        for v in rows:
            need(v['bad']==(v['V']!=v['cuePair']),'case')
            if v[flag]:a[int(v['V']==v['pair']),int(v['V']==v['cue'])]+=1
        eq(a.ravel(),[z[part][key] for key in ['neither','groupsOnly','suffixOnly','either']]);n+=4
    return n
def identitycheck():
    r=read(ia.D/'conclusion.json');rows=lines(ia.D);n=0
    for tag,block in r.items():
        for name,stat in block.items():
            a=[x for x in rows if x['case'].rsplit('_',1)[0]==tag+'_'+name]
            b=[x for x in a if x['aa']<x['ab'] and x['aa']<x['ba'] and x['bb']<x['ab'] and x['bb']<x['ba']]
            eq([len(a),len(b),sum(x['known'] for x in b)],[85,stat['full'],stat['known']]);n+=3
    return n
def reduced(mod):
    z=np.load(mod.D/'scores.npz')
    for mode in ['native','tail32']:
        for name,fn in [('ten',color),('eleven',center)]:
            a=fn(z[mode])
            yield mode+'_'+name,a[:,::2]-a[:,1::2]

def contrast(x,j,tag):
    # Each directed pair appears twice with opposite signs, which cancels in the ratios.
    a=x[j*680:(j+1)*680]
    if tag=='species':return a
    r=np.arange(680)%8<4
    return a[r]-a[~r]

def factors(x,labels,key,r):
    n=0
    for j,fr in enumerate(FRAMES):
        for tag in ['species','double']:
            u=r[key+'_'+fr+'_'+tag]
            t=contrast(x[0]-x[-1],j,tag);ps=[]
            for i,name in enumerate(labels):
                d=[v-x[k+2**i] for k,v in enumerate(x) if not (k>>i)&1]
                p=contrast(np.mean(d,axis=0),j,tag)
                ps.append(p)
                eq(score0(t,p),u[name]['R'][0]);eq(np.sum(p*t)/np.sum(t*t),u[name]['signed'][0]);n+=2
            eq(np.sum(sum(ps)**2)/np.sum(t*t),1.-u['joint']['R'][0]);n+=1
    return n
def cube4(v,kind,ref=None):
    # Absolute donor index per arm, independent of the stage's compact column formula.
    import itertools
    names={'routes':'ECP','dose':'ECPD','suffix':'ENSP'}[kind]
    mod={'routes':rt,'dose':ds,'suffix':sx}[kind]
    rows=np.arange(N)
    for rev in itertools.product([0,2],repeat=len(names)):
        a=dict(zip(names,rev[::-1]));c=a.get('N',a.get('C'))
        selected=[a['E']^c,a['P']^c,'base']
        if kind=='dose':selected[2]='truePart' if a['P']==a['D'] else 'otherPart'
        if kind=='suffix':selected.extend([a['S']^c])
        idx=mod.SPEC.index(selected)
        yield v[rows^c,idx]
def factorials():
    n=0
    for mod in [rt,ds,sx]:
        z=read(mod.D/'conclusion.json')
        for name,v in reduced(mod):
            if mod is rt:
                n+=factors(list(cube4(v,'routes')),'ECP',name+'_response',z)
            if mod is ds:
                a=list(cube4(v,'dose'))
                b=list(cube4(dict(reduced(rt))[name],'routes'))*2
                n+=factors(a,'ECPD',name+'_response',z)
                n+=factors([x-y for x,y in zip(b,a)],'ECPD',name+'_interaction',z)
            if mod is sx:
                # Both neighboring arms have the same E, P and suffix. Move fixed dose into the base position.
                x=list(cube4(v,'suffix'));h=list(cube4(np.roll(v,-1,axis=1),'suffix'))
                n+=factors(x,'ENSP',name+'_direct',z)
                n+=factors(h,'ENSP',name+'_shared',z)
                n+=factors([a-b for a,b in zip(x,h)],'ENSP',name+'_interaction',z)
    return n
def endpointcheck():
    n=0;rows=lines(ep.D);z=read(ep.D/'conclusion.json')
    for tag,guide in z.items():
        items=[r for r in rows if r['case'].startswith(tag+'_')]
        for name,g in guide.items():
            a=[r for r in items if name=='all' or r[name]]
            eq(len(a),g['n']);n+=1
            for k in ['N','S']:
                same=sum(r[k]==r['C'] for r in a)
                delta=sum(r[k]==r['C']!=r['self'] for r in a)
                eq([len(a)-same,delta],[g[k]['bad'],g[k]['covered']]);n+=2
    return n
def main():
    wide.disk(BASE);print(parent.now(),'verify inputs',flush=True)
    prior04();z={}
    for mod in [rk,rt,stop,ds,ia,sx,ep]:
        z[mod.ROOT.name]=restore(mod) if mod!=stop else bad(mod,ds.BAD,'ValueError: dosage')
    for m,pars in [(rt,[rk]),(stop,[rt]),(ds,[rt]),(ia,[rt]),(sx,[ds,rt]),(ep,[sx,ia])]:
        for p,v in zip(pars,[m.PAR,getattr(m,'SUB',None)]):
            w=z[p.ROOT.name]
            need(w['index']==v and w['end']<=z[m.ROOT.name]['start'],'dependency')
    for a,b in [('routes','dose'),('dose','fixed'),('fixed','suffix')]:
        need(z[a]['end']<=z[b]['start'],'serial')
    print(parent.now(),'check independent reductions',flush=True)
    counts=dict(risk=riskcheck(),identity=identitycheck(),factorial=factorials(),endpoint=endpointcheck())
    out=dict(script=file_sha(HERE/'p4504_verify.py'),previous=REF04,stages=z,counts=counts,
             bytes=sum(x['bytes'] for x in z.values()),scope='same host exposed analysis only, no upload or registration')
    target=BASE/'audit.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit')
    print(parent.now(),counts,out['bytes'],file_sha(target))
if __name__=='__main__':main()
