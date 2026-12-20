"""Independent index, arm-source & numeric reductions; local P4506 only."""
from p4506_base import *
import p4506_overlap as ov,p4506_risk as risk,p4506_entry as original,p4506_replay as replay
import p4506_cross as cr,p4506_suffix as suf,p4506_contract as contract
from p4496_verify import eq,color,score0
import p4506_unit as unit
import p4506_counter as counter
def stage(mod):
    name=mod.ROOT.name;d=mod.D
    print(parent.now(),name,flush=True)
    plan,q,s=mod.design();ix=read(d/'index.json')
    need(plan==read(mod.ROOT/'offline_plan.json') and digest(plan)==ix['plan'],'plan '+name)
    z=read(mod.ROOT/'local_scope.json')
    need(ix['offline'] and ix['run_id'] is ix['receipt'] is None and ix['exception']==EXEMPT and not (mod.ROOT/'preflight.json').exists(),'scope')
    need(all(ix[key]==v for key,v in z.items()) and s==read(d/'selection.json'),'selection')
    need(src.inventory(d)==ix['files'],'index')
    if (d/'runtime.json').exists():
        v=read(d/'runtime.json')
        need(v['receipt'] is None and v['offline'] and v['plan']==file_sha(mod.ROOT/'offline_plan.json') and v['runtime']==b.runtime_identity(),'runtime')
    if mod==original:
        need(ix['state']=='failed' and 'Index put requires' in ix['error'] and file_sha(d/'index.json')==replay.FAILED,'original')
    else:
        need(ix['state']=='completed','completion')
        data,rows,table=mod.score(q,s,False)
        need(data==read(d/'conclusion.json') and rows==lines(d),'numerics')
        for filename,items in [('cases.csv',rows),('pairs.csv',table)]:
            need((d/filename).exists(),'table missing')
            src.write_csv(d/filename,items)
    size=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file())
    need(size<72*2**20,'budget')
    return dict(state=ix['state'],start=ix['start'],end=ix['end'],bytes=size,plan=ix['plan'],index=file_sha(d/'index.json'))
def panels(x):
    for k in ['native','tail32']:
        y=x[k][...,:11].astype(float)
        for name,a in [('ten',color(y)),('eleven',y-y.mean(-1,keepdims=True))]:
            for j,f in enumerate(FRAMES):
                z=np.split(a,2)[j]
                yield '_'.join([k,name,f,'single']),z
                h=z.reshape(85,2,2,2,32,-1)
                yield '_'.join([k,name,f,'double']),h[:,0,0]-h[:,0,1]-h[:,1,0]+h[:,1,1]
def independent():
    rp=read(replay.D/'conclusion.json');sv=read(suf.D/'conclusion.json')
    src0=np.load(pl.D/'scores.npz');c=np.load(replay.D/'scores.npz');v=np.load(suf.D/'scores.npz')
    n=0;rs=read(risk.D/'conclusion.json')
    for m in ['native','tail32']:
        donor=src0[m][:,1,:11].argmax(1)
        for z,r,base,labels in [(c,rp,16,replay.tr.NAMES),(v,sv,1,suf.val.NAMES)]:
            y=z[m][:,:,:11].argmax(2);eq(y[:,0],donor)
            for a,name in enumerate(labels):
                b1=y[:,a]!=donor;d1=y[:,base]!=donor
                u=r['top'][m][name]
                eq([sum(b1),sum(b1&~d1),sum(d1&~b1)],[u['bad'],u['new'],u['rescued']]);n+=3
        bad=v[m][:,[1,2,3],:11].argmax(-1)!=donor[:,None]
        eq(bad[:,2],c[m][:,16,:11].argmax(-1)!=donor)
        p=read(ov.D/'conclusion.json')[m]['all']
        eq([*bad.sum(0),sum(bad[:,1]&bad[:,2]),sum(bad[:,1]&~bad[:,2]),sum(~bad[:,1]&bad[:,2])],
           [p[j] for j in ['N','NV','C','both','onlyNV','onlyC']]);n+=7
        # risk uses the RECEIVER order, unlike the donor-indexed entry and suffix.
        for a,k in enumerate(['N','NV','C']):
            gap=np.sort(v[m][:,1+a,:11].astype(float),axis=1)
            order=np.arange(N)^2
            for j,fr in enumerate(FRAMES):
                ix=order[680*j:680*(j+1)]
                pick=sorted(ix,key=lambda u:gap[u,-1]-gap[u,-2])[:136]
                eq(sum(bad[pick,a]),rs[m+'_'+k+'_'+fr]['post']['captured']);n+=1
    for key,x in panels(c):
        r=rp[key]
        for i,label in enumerate(replay.tr.NAMES[:10]):
            eq(score0(x[...,16,:]-x[...,0,:],x[...,i,:]-x[...,0,:]),r[label]['R'][0]);n+=1
        t=x[...,31,:]-x[...,16,:]
        for i,k in enumerate(['B28H6','B28H7','B30H5','B30H6']):
            eq(score0(t,x[...,16+2**i,:]-x[...,16,:]),r[k]['R'][0])
            eq(score0(t,x[...,31,:]-x[...,31-2**i,:]),r[k]['last']['R'][0]);n+=2
        eq(score0(t,x[...,21,:]-x[...,16,:]),r['targets']['R'][0]);n+=1
    for key,x in panels(v):
        r=sv[key];t=x[...,2,:]-x[...,1,:]
        for a in [*range(4,12),*range(20,26)]:
            eq(score0(t,x[...,a,:]-x[...,1,:]),r[suf.val.NAMES[a]]['R'][0]);n+=1
        eq(score0(t,x[...,26,:]-x[...,1,:]),r['G36']['simple'][0]);n+=1
        eq(score0(x[...,0,:]-x[...,28,:],x[...,3,:]-x[...,2,:]),r['transferK']['R'][0])
        eq(score0(x[...,28,:]-x[...,27,:],t),r['transferV']['R'][0]);n+=2
    return n

def units():
    n=0;res=read(unit.D/'conclusion.json')
    for m,cards in [(replay,[('heads',16,31,21),('h28',16,31,17),('h30',16,31,20)]),
                    (suf,[('part',1,2,20),('early',1,2,22)])]:
        raw=np.load(m.D/'unit.npy')
        x=(raw.astype('uint32')<<16).view('float32').astype(float)
        for j,fr in enumerate(FRAMES):
            a=np.split(x,2)[j];z=a.reshape(85,2,2,2,-1)
            for tag,y in [('single',a),('double',z[:,0,0]+z[:,1,1]-z[:,1,0]-z[:,0,1])]:
                for key,h,t,p in cards:
                    eq(score0(y[...,t]-y[...,h],y[...,p]-y[...,h]),res['unit_'+fr+'_'+tag][key]['R'][0]);n+=1
    raw=np.load(replay.D/'unit.npy');out=read(counter.D/'conclusion.json')
    data=np.load(replay.D/'scores.npz')
    def top(x):
        t=x[:,:,:11].astype(float);s=np.sort(t,axis=-1)
        return np.where(s[:,:,-1]!=s[:,:,-2],np.argsort(t,axis=-1)[:,:,-1],-1)
    a=top(data['native']);b0=top(data['tail32'])
    for name,h,k in counter.TEST:
        mask=(raw[:,h]==raw[:,k])&(a[:,h]!=a[:,k])&(a[:,h]>=0)&(a[:,k]>=0)
        eq(sum(mask),out[name]['all']['counter'])
        eq(sum(mask&(a[:,h]==b0[:,h])&(a[:,k]==b0[:,k])),out[name]['all']['repeat']);n+=2
    return n
def crosschecks():
    r=read(cr.D/'conclusion.json');n=0
    a=np.load(cr.D/'scores.npz')
    for key,x in panels(a):
        t=x[...,2,:]-x[...,1,:]
        for bit,lbl in enumerate(['earlyP','earlyRest','laterP','laterRest']):
            j=2**bit
            eq(score0(t,x[...,4+j,:]-x[...,4,:]),r[key][lbl]['R'][0]);n+=1
            eq(score0(t,x[...,19,:]-x[...,19-j,:]),r[key][lbl]['last']['R'][0]);n+=1
        for k,idx,i in [('early',5,25),('part',9,27),('suffix',2,29)]:
            target=x[...,idx,:]-x[...,1,:]
            eq(score0(target,x[...,i,:]-x[...,1,:]),r[key]['alias_'+k]['R'][0]);n+=1
            if key.endswith('single'):
                z=x.reshape(85,8,32,-1)
                dif=z[:,:4]-z[:,4:]
                d=np.linalg.norm(dif-dif[:,:,idx:idx+1],axis=-1)
                eq((d[:,:,i]<d[:,:,i+1]).all(1).sum(),r[key[:-6]+'alias'][k]['matched']);n+=1
    sources=np.load(cr.D/'sources.npz')['scheme']
    for l,a in enumerate(sources,23):
        for i in range(16):
            for j in range(2):
                v=0 if (i//(2**(j+(2 if l>27 else 0))))%2 else 2
                need((a[i+4,j]==v).all(),'source');n+=1
        for i in range(25,31):
            arc=(1 if i%2==1 else 3)
            need((a[i,0]==(2 if i<27 and l>27 else arc)).all() and (a[i,1]==(arc if i>=29 else 2)).all(),'alias origin')
            n+=2
    return n
@threadpool_limits.wrap(limits=3)
def main():
    live.disk(BASE);print(parent.now(),'P4506 verification',flush=True)
    replay.prior();contract.headfixture();contract.fixture()
    z={m.ROOT.name:stage(m) for m in [ov,original,suf,risk,replay,unit,counter,cr]}
    for a,b0 in [('entry','suffix'),('suffix','replay'),('replay','cross')]:
        need(z[a]['end']<=z[b0]['start'],'serial')
    v=dict(script=file_sha(HERE/'p4506_verify.py'),contract=file_sha(HERE/'p4506_contract.py'),prior=REF06,
           stages=z,checks=dict(direct=independent(),cross=crosschecks(),unit=units()),exception=EXEMPT,
           preliminary_plan=file_sha(ov.ROOT/'plan.json'),bytes=sum(v['bytes'] for v in z.values()))
    f=BASE/'audit.json'
    if not f.exists():save(f,v)
    need(read(f)==v,'audit')
    print(parent.now(),v['checks'],v['bytes'],file_sha(f),flush=True)
if __name__=='__main__':main()
