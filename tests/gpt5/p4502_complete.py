"""P4502 last-stage readback plus independent score calculations."""
from p4502_base import *
import p4502_verify as core,p4502_keys as keys
from p4496_verify import restore,eq,color
def check():
    r=read(keys.D/'conclusion.json');n=0
    vals=dict(np.load(keys.D/'scores.npz'))
    vals['unit']=f64(np.load(keys.D/'unit.npy'))[:,:,None]
    for mode,x in vals.items():
        spaces={'z':x} if mode=='unit' else dict(ten=color(x),eleven=center(x))
        for space,z in spaces.items():
            for j,fr in enumerate(FRAMES):
                for tag,y in core.contrasts(z,j).items():
                    if tag=='single':continue
                    effect=y[...,:14,:]-y[...,14:,:]
                    t=effect[...,0,:]-effect[...,1,:]
                    a=r['_'.join([mode,space,fr,tag])]
                    for k,i,b in [('V',3,2),('K',2,3)]+[(f'B{l}',2*l-42,2*l-41) for l in range(23,28)]:
                        p=effect[...,0,:]-effect[...,i,:]
                        m=effect[...,b,:]-effect[...,1,:]
                        for u,d in [('alone',p),('last',m),('mean',(t+effect[...,b,:]-effect[...,i,:])/2)]:
                            core.check_fit(t,d,a[k][u]);n+=2
    return n
def main():
    wide.disk(BASE)
    z=read(BASE/'audit.json')
    need(file_sha(BASE/'audit.json')==keys.CORE and file_sha(HERE/'p4502_verify.py')==z['script'],'core')
    for k,v in z['stages'].items():
        d=BASE/k/'local';ix=d/'index.json'
        need(file_sha(ix)==v['index'] and src.inventory(d)==read(ix)['files'] and
             file_sha(d.parent/'plan.json')==v['plan'] and file_sha(d.parent/'preflight.json')==v['receipt'],'stage '+k)
    for k in ['plan','receipt']:
        need(file_sha(BASE/'block'/('plan.json' if k=='plan' else 'preflight.json'))==z['block'][k],'unused')
    a=restore(keys)
    need(z['stages']['windows']['index']==keys.PAR and z['stages']['windows']['end']<=a['start'],'dependency')
    z['stages']['keys']=a;z['counts']['keys']=check();z['bytes']+=a['bytes']
    z.update(core=keys.CORE,core_script=z['script'],script=file_sha(HERE/'p4502_complete.py'))
    path=BASE/'complete.json'
    if not path.exists():save(path,z)
    need(z==read(path),'manifest')
    print(parent.now(),z['counts'],z['bytes'],file_sha(path))
if __name__=='__main__':main()
