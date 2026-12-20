"""Verify seven stages and recompute module comparisons from the saved effect vectors."""
import p4486_final as prior,p4486_pieces as pieces
from p4486_final import (audit,np,BASE,read,save,file_sha,HERE,need,src,lines,threadpool_limits,pair,tan,eff,check_write)
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    path0=BASE/'complete.json'
    need(file_sha(path0)==pieces.PAR,'first six')
    out=read(path0)
    modules=[pair,tan,eff,prior.prev.risk,prior.ctx,prior.m]
    for mod in modules:need(audit.stage(mod)==out['stages'][mod.ROOT.name],'prior '+mod.ROOT.name)
    s0=audit.stage(pieces)
    need(out['stages']['context']['end']<s0['start'],'serial')
    _,q,s=pieces.design()
    rep,t,a=pieces.score(q,s,False)
    need(rep==read(pieces.D/'conclusion.json') and t==lines(pieces.D),'module replay')
    src.write_csv(pieces.D/'pairs.csv',a)
    x=np.load(eff.D/'scores.npy')
    h=np.load(pieces.D/'response.npz')['y'].astype(float)
    v=(x[:,eff.idx('alias+'),:11].astype(float)-x[:,eff.idx('alias-'),:11].astype(float))*.5
    v-=v.mean(-1,keepdims=True)
    for k,sl in pair.SPLITS.items():
        ix=slice(sl.start*8,sl.stop*8);r=rep[k]
        for j,name in enumerate(pieces.DIR):
            p=1-((h[j,ix]-v[ix])**2).sum()/(v[ix]**2).sum()
            need(abs(p-r['tests'][name]['simple'][0])<1e-10,'window')
    out['stages']['pieces']=s0;out['bytes']+=s0['bytes']
    out.update(six=pieces.PAR,windows=len(pieces.DIR),audit_script=file_sha(HERE/'p4486_audit.py'))
    path=BASE/'audit.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'last')
    print(out['bytes'],file_sha(path))
if __name__=='__main__':main()
