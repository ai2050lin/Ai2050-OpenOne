"""Verify primary audit remains intact and check both name directions against all rivals."""
from p4490_base import *
import p4490_rivals as m,p4473_verify as audit
def main():
    disk(BASE);m.prior()
    a=read(BASE/'audit.json')
    need(file_sha(HERE/'p4490_verify.py')==a['script'],'script')
    import p4490_precision as precision,p4490_relay as relay
    for mod in [relay,precision,m.alias,m.units]:
        ref=a['stages'][mod.ROOT.name]
        need(read(mod.D/'index.json')['files']==src.inventory(mod.D) and file_sha(mod.D/'index.json')==ref['index'],'files')
    stage=audit.stage(m)
    _,q,s=m.design()
    need(s==read(m.D/'selection.json'),'options')
    report,tab,summary=m.score(q,s,False)
    need(report==read(m.D/'conclusion.json') and tab==lines(m.D),'rival results')
    src.write_csv(m.D/'cases.csv',tab);src.write_csv(m.D/'pairs.csv',summary)
    n=0
    for i,key in enumerate(m.METHODS):
        mat=m.inputs(key)
        for j in range(170):
            t=tab[170*i+j]
            good=True;outer=True
            for x in mat:
                threshold=x[j,j]-1e-12
                rivals=np.maximum(x[j],x[:,j])
                good=bool(good and rivals[j^1]<threshold)
                outer=bool(outer and np.max(rivals[np.arange(170)//2!=j//2])<threshold)
            need(t['method']==key and t['local']==good and t['outside']==outer and t['hit']==(good and outer),'classification')
            n+=1
    obj=dict(stages=dict(**a['stages'],rivals=stage),count=n,source=m.A,scope=a['scope'],
             bytes=a['bytes']+stage['bytes'],script=file_sha(HERE/'p4490_final.py'))
    dest=BASE/'complete.json'
    if not dest.exists():save(dest,obj)
    need(read(dest)==obj,'readback')
    print(parent.now(),n,obj['bytes'],file_sha(dest))
if __name__=='__main__':main()
