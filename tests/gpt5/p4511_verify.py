"""Re-index by semantic donor IDs, reconstruct key panels and verify stage links."""
from p4511_transfer import *
from p4511_effects import SD
from p4511_map import MD
from p4511_factor import FACT
from p4511_names import MATERIAL
from p4511_aliases import AL11
import json
def independent(q):
    count=0
    def same(x,y):
        nonlocal count
        eq(x,y);count+=1
    donor=np.load(D11/'map.npy')
    base=testrows(q);raw=np.load(D11/'scores.npz');end=np.load(T11/'scores.npz')
    target=np.load(D11/'units.npz')
    for l in [28,30]:
        h=f64(np.load(probe.D/f'head{l}.npy')[:,0,:128])
        a=target['targets'+str(l)]
        for j,k in [(0,0),(4,1),(16,2)]:same(a[:,j:j+4],h[donor[:,k]])
        same(a[:,20:24].mean(1),a[:,:4].mean(1))
    need(np.array_equal(np.load(T11/'donors.npy'),np.column_stack([donor[:,0,:2],donor[:,2,:2]])),'terminal donors')
    same(np.load(T11/'direction.npy'),directions(q))
    A=read(SD/'conclusion.json')
    B=read(FACT/'local'/'conclusion.json')
    M=read(MD/'conclusion.json')['results'];alias=read(AL11/'local'/'conclusion.json')
    P=read(PART/'local'/'conclusion.json')['panels']
    T=read(RR/'local'/'conclusion.json')['panels']
    pred=np.load(MD/'forecast.npz');conditional=np.load(PART/'local'/'forecast.npz');an=np.load(AL11/'local'/'forecast.npz')
    for mode in ['native','tail32']:
        x=color(raw[mode]);e=color(end[mode])
        for j,frame in enumerate(FRAMES):
            for p,organ in enumerate(['flower','fruit']):
                tag=mode+'_'+frame+'_'+organ
                idx=np.arange(680*j,680*j+680,8)+4*p
                def response(i,reg,offset):
                    # Read absolute source by name, independent of relative layout in effects.
                    h=offset+2*((i%2)^reg)
                    sign=np.where(i%4<2,1.,-1.)
                    return (x[i,h+1]-x[i,h])*sign[:,None]
                def select(k,arm):
                    return np.stack([response(idx+i,k,arm) for i in range(4)],1)
                def C(a,b0):return 2*np.sum(a*b0)/(np.sum(a**2)+np.sum(b0**2))
                for arm,key in [(0,'both'),(4,'otherFrame'),(8,'B28'),(12,'B30'),(16,'otherPart'),(20,'center'),(24,'roll'),(28,'adj')]:
                    y=np.stack([select(0,arm),select(1,arm)],2)
                    v=A['panels'][tag+'_ten_'+key+'_all']
                    same(C(y[:,::2],y[:,1::2]),v['receiver'][0])
                    same(C(y[:,:,0],y[:,:,1]),v['donor'][0])
                for k,name in enumerate(['taxon','common']):
                    label=tag+'_'+name
                    y=select(k,0)
                    alt=np.stack([response((idx+i)^4,k,16) for i in range(4)],1)
                    i=j*340+np.arange(85)*4+2*p+k
                    for m in ['pair','one','k16','same','opposite']:
                        same(score0(y,pred[m][i,None,:10]),M[label+'_ten'][m]['R'][0])
                    same(score0(y,an['joint'][i,None]),alias['forecast'][label]['joint']['R'][0])
                    for m in ['shared','token','hs27','hs19','crossFit']:
                        yp=conditional[m][i,:,:,:10]
                        same(score0(alt,yp[:,1-p]),P[label+'_opposite_ten'][m]['R'][0])
                        same(score0((alt-y)*(1-2*p),yp[:,1]-yp[:,0]),P[label+'_change_ten'][m]['R'][0])
                def E(organ,group):
                    ii=np.arange(680*j,680*j+680,8)[:,None]+4*organ+np.arange(4)
                    a0=group*4+2*(p^organ)
                    return e[ii,a0+1]-e[ii,a0]
                t=E(1,0)-E(0,0)
                for h,way in enumerate(['first','last']):
                    rep=T[tag+'_'+way+'_ten']
                    for l,code in [(1,'E19'),(2,'E23'),(3,'E27'),(4,'full_scalar'),(5,'full_remainder')]:
                        same(score0(t,(E(h,l)-E(h,0))*(1-2*h)),rep[code]['R'][0])
                n0=select(0,0);n1=select(1,0)
                target0=n1[:,1::2]-n0[:,::2]
                for path,name in [(n1[:,::2]-n0[:,::2],'first'),(n1[:,1::2]-n0[:,1::2],'last')]:
                    same(score0(target0,path),B[mode+'_'+frame+'_ten_name_'+organ]['donor_'+name]['R'][0])
            def Y(p,d):
                ii=np.arange(680*j,680*j+680,8)[:,None]+4*p+np.arange(4)
                k=16*(p^d)
                return x[ii,k+1]-x[ii,k]
            t=Y(1,1)-Y(0,0)
            for y0,key in [(Y(1,0)-Y(0,0),'first'),(Y(1,1)-Y(0,1),'last')]:
                same(score0(t,y0),B[mode+'_'+frame+'_ten_part_same']['receiver_'+key]['R'][0])
    top=np.stack([raw[k][:,:,:11].argmax(-1) for k in ['native','tail32']])
    ok=(top[0,:,28]==top[1,:,28])&(top[0,:,1]==top[1,:,1])&(top[0,:,1]!=top[0,:,28])
    same(ok.sum(),88)
    same((ok&(top[:,:,2]==top[:,:,0]).all(0)&(top[:,:,3]==top[:,:,1]).all(0)).sum(),A['top']['paired']['both']['replicate88'])
    return count
def examples(q):
    t=testrows(q)
    raw=np.load(D11/'scores.npz')
    end=np.load(T11/'scores.npz')
    out={}
    for i in [80,81,82,83,84,85,86,87,760,761,764,765,1103,841]:
        r=t[i];donors=rowmap(q)[i]
        z=out[str(i)]=dict(name=r['noun'],family=r['family'],case=r['case_id'],text=r['text'],gold=r['gold'],
                           donorNames=[t[k]['noun'] for k in donors[0]],ids=donors.tolist())
        for mode in ['native','tail32']:
            z[mode]=dict(cross=raw[mode][i,:,:11].tolist(),terminal=end[mode][i,:,:11].tolist())
    return dict(colors=q['design']['colors'],cross=NAMES11,groups=GROUPS,examples=out)
@threadpool_limits.wrap(limits=3)
def main():
    q=check11();plan=design11(q);ix=verify11(plan);it=check_t()
    need(check(q)==ix['anchors'],'anchors')
    files={k.name:file_sha(k) for k in sorted(HERE.glob('p4511_*.py'))}
    stages={}
    for k in ['cross','effects','map','aliases','names','factor','conditional','terminal','transfer']:
        root=BASE11/k;d=root/'local'
        run=read(d/'index.json');spec=read(root/'offline_plan.json')
        need(run['state']=='completed' and run['files']==src.inventory(d) and spec['receipt'] is None and
             run['plan']==digest(spec)==file_sha(root/'offline_plan.json'),'stage '+k)
        if k!='cross':need(files['p4511_'+k+'.py']==spec['code'],'code '+k)
        if k in ('cross','terminal'):
            token=read(d/'runtime.json')
            need(token['offline'] and token['plan']==run['plan'],'runtime')
        stages[k]=dict(start=run['start'],end=run['end'],plan=run['plan'],index=file_sha(d/'index.json'))
    print(parent.now(),'stages',len(stages),flush=True)
    n=independent(q)
    path=BASE11/'examples.json';ex=examples(q)
    if not path.exists():save(path,ex)
    need(ex==read(path),'example')
    item=dict(phase=4511,scope=SCOPE11,receipt=None,prior=REF10,code=files,stages=stages,checks=n,cross=ix['anchors'],
              terminal=it['anchors'],examples=file_sha(path))
    dest=BASE11/'audit.json'
    if not dest.exists():save(dest,item)
    need(read(dest)==item,'verification')
    print(parent.now(),n,file_sha(dest))
if __name__=='__main__':main()
