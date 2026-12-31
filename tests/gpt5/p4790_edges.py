"""Exploratory test of individual nodes and a controlled direct path into the nine at B36."""
from p4790_audit import *
T=R/'edges'
rec=[0,1,12,37,41,54,61];strict=[30,150,21,108]
def design(cases):
    q=read(H/'assign.json');out=[]
    for i in rec:
        for f in (0,1):
            a=[make(i,f,k) for k in ['raw','off','active','restore']]
            for u in doc['shared']:
                for k in ('remove','alone'):a.append(make(i,f,k+str(u)))
            for d in q['donors']:
                a.append(make(i,f,'joint',2*d+f))
            for d in strict:
                for n in ['M29','M22','A29']:
                    for k in ['G','U','GU']:a.append(make(i,f,n+k,2*d+f))
            out.extend(a)
    return out
def planned():
    tr=np.load(R/'glm/trace.npz');c=tr['components'].astype(float);rms=tr['rms']
    keep=tr['keep'].tolist();u=[keep.index(k)for k in doc['shared']];ctrl=[keep.index(k)for k in doc['ctrl']]
    w=read_down('glm',keep);native=tr['z0'][2][:,u].astype(float);y=native@w[:,u].T;active=tr['z0'][2][:,ctrl]@w[:,ctrl].T
    gu=tr['rawGU'].astype(float);changes=[];rescales=[];coeff=[]
    ix={'M29':np.arange(29,36)*2+2,'M22':np.arange(22,29)*2+2,'A29':np.arange(29,36)*2+1}
    for r in design(rows):
        s=r['seq'];j=r['source'];a=r['arm'];base=native[s];z=base.copy();scale=1.
        if a=='off':z*=0
        if a.startswith(('alone','remove')):
            k=doc['shared'].index(int(re.search(r'\d+',a)[0]))
            if a.startswith('alone'):z*=0;z[k]=base[k]
            else:z[k]=0
        if j!=None:
            if a=='joint':z=native[j]
            else:
                v=gu[s].copy()
                # Exchange only direct additive projections into G or U, keeping other blocks and receiver RMS fixed.
                h=ix[a[:3]];diff=(c[j,h]-c[s,h]).sum(0)/rms[s]
                if 'G'in a[3:]:v[:9]+=diff[:9]
                if 'U'in a[3:]:v[9:]+=diff[9:]
                z=v[:9]/(1+np.exp(-v[:9]))*v[9:]
            scale=np.linalg.norm(y[s])/np.linalg.norm(z@w[:,u].T)
            z=z*scale
        dx=(z-base)@w[:,u].T
        if a=='active':dx=-active[s]*np.linalg.norm(y[s])/np.linalg.norm(active[s])
        changes.append(dx);rescales.append(scale);coeff.append(z)
    return np.asarray(changes),np.asarray(rescales),np.asarray(coeff)
def edge_patch(b,z,base,g,data,traces,y):
    import torch as t
    dx,sc,cf=planned()
    own=z[:,g[0]]@b.mlp.down_proj.weight[:,g[0]].T
    delta=t.tensor(dx,dtype=t.float32,device='cuda')
    idx=[j for j,r in enumerate(data)if r['arm']=='off']
    err=float((delta[idx]+own[base[idx]]).abs().max())
    assert err<.0001
    traces.update(change=dx,coef=cf,scale=sc,error=np.array(err))
    return delta
if __name__=='__main__':
    if 'prepare' in sys.argv:
        check_write(T,10<<30);T.mkdir(exist_ok=True);assert not (T/'seal.json').exists()
        write(T/'panel.json',rows);write(T/'glm.json',doc)
        print(len(design(rows)),planned()[0].shape)
        write(T/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [T/'panel.json',T/'glm.json',T/'plan.md',R/'seal.json',R/'glm/trace.npz',H/'assign.json',src/'p4790_run.py',src/'p4790_edges.py',src/'p4790_audit.py',src/'p4790_cross.py',src/'p4790_panel.py']})
    else:
        import p4790_run as engine
        engine.R=T;engine.design=design;engine.patch=edge_patch;engine.go('glm')
