"""P4504 supplement, independent contrast normalization, no model execution."""
from p4504_base import *
from p4496_verify import restore,eq
import p4504_energy as ca,p4504_cancel as stopped
from p4494_verify import bad
def main():
    wide.disk(BASE);a=BASE/'audit.json'
    need(file_sha(a)=='40fa1f20c940b7c89bbc8fd5cd2e674b7cc723f83b853f6865aa1a7ca819c4f5','audit')
    z=read(a);need(file_sha(HERE/'p4504_verify.py')==z['script'],'script')
    for k,v in z['stages'].items():
        d=BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
    stop=bad(stopped,ca.BAD,"multiple values for keyword argument 'target'")
    x=restore(ca)
    need(ca.PAR==z['stages']['endpoint']['index'] and ca.SUB==z['stages']['suffix']['index']
         and z['stages']['endpoint']['end']<=x['start'],'parents')
    rep=read(ca.D/'conclusion.json');n=0
    for tag,(original,b,h,c) in ca.cubes(ca.D):
        def norms(y):
            v=y.reshape(85,2,2,2,2,11)
            yield np.sum(v*v)
            t=np.concatenate((v[...,:9],v[...,10:]),axis=-1)
            t-=t.mean(-1,keepdims=True)
            yield np.sum(t*t)
            for k in [4,2,1]:
                t=np.diff(t,axis=k)/np.sqrt(2)
                yield np.sum(t*t)
        den=list(norms(c-original))
        for name,y in [('N',b),('S',h)]:
            err=list(norms(c-y))
            for i,k in enumerate(['full','ten','response','species','double']):
                u=rep[tag][name][k]
                eq([1-err[i]/den[i],err[i]/err[0],den[i]/den[0],(err[max(0,i-1)]-err[i])/err[0]],
                   [u[j][0] for j in ['R','residual','target','removed']]);n+=4
    z['core']=file_sha(a);z['core_script']=z['script'];z['script']=file_sha(HERE/'p4504_complete.py')
    z['stages']['cancel']=stop;z['stages']['energy']=x;z['counts']['energy']=n
    z['bytes']+=x['bytes']+stop['bytes']
    path=BASE/'complete.json'
    if not path.exists():save(path,z)
    need(read(path)==z,'immutable')
    print(parent.now(),z['counts'],z['bytes'],file_sha(path))
if __name__=='__main__':main()
