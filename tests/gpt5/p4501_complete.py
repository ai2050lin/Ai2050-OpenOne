"""Add the behavioral counterexamples to the local verified inventory."""
from p4501_base import *
from p4496_verify import restore,eq
import p4501_risk as rs,p4501_mix as mix
AUDIT='20db6aac95f978b778d39e948b54a182eba58b7fc4c2fe806e1ad75d1be372e1'
def main():
    wide.disk(BASE)
    p=BASE/'audit.json'
    need(file_sha(p)==AUDIT,'root')
    v=read(p);need(file_sha(HERE/'p4501_verify.py')==v['script'],'script')
    stages=v['stages']
    for k,r in stages.items():
        path=BASE/k/'local'
        need(file_sha(path/'index.json')==r['index'] and src.inventory(path)==read(path/'index.json')['files'] and
             file_sha(path.parent/'plan.json')==r['plan'] and file_sha(path.parent/'preflight.json')==r['receipt'],'stage')
    stages['risk']=restore(rs)
    need(stages['mix']['index']==rs.PAR and stages['joint']['index']==rs.SUB and
         stages['mix']['end']<=stages['risk']['start'],'order')
    n=0;records=lines(rs.D);rep=read(rs.D/'conclusion.json')
    for m,z in np.load(mix.D/'scores.npz').items():
        for a,b0 in rs.COMPS:
            key=m+'_'+a+'_'+b0
            cases=[r for r in records if r['case'].startswith(key+'_')]
            for i,f in enumerate(FRAMES):
                y=one99(z,i)[:,:,:11].argmax(-1)
                base=y[:,0];t=y[:,mix.idx(a)];p=y[:,mix.idx(b0)]
                u=rep[key][f]
                eq([int(((base!=t)&(p==t)).sum()),int(((base==t)&(p!=t)).sum()),int((base!=t).sum())],
                  [u['reproduced'],u['extra'],u['switched']]);n+=3
            need(len(cases)==sum(rep[key][f]['switched']-rep[key][f]['reproduced']+rep[key][f]['extra'] for f in FRAMES),'count')
    out=dict(core=AUDIT,core_script=v['script'],script=file_sha(HERE/'p4501_complete.py'),stages=stages,counts=dict(v['counts'],risk=n),
       previous=REF01,bytes=sum(t['bytes'] for t in stages.values()),scope=v['scope'])
    target=BASE/'complete.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit')
    print(parent.now(),out['counts'],out['bytes'],file_sha(target))
if __name__=='__main__':main()
