"""Complete local audit; no remote writes."""
import p4486_verify as prev,p4486_match as m,p4486_context as ctx
from p4486_verify import audit,np,BASE,read,save,file_sha,HERE,need,src,lines,threadpool_limits,pair,tan,eff,check_write
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20)
    prev.main()
    parent=BASE/'verification.json'
    need(file_sha(parent)==m.PAR==ctx.PAR,'initial four')
    report=read(parent)
    for mod in [ctx,m]:
        st=audit.stage(mod);mod.prior()
        _,q,s=mod.design()
        rep,tab,stats=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay')
        src.write_csv(mod.D/'pairs.csv',stats)
        report['stages'][mod.ROOT.name]=st;report['bytes']+=st['bytes']
    need(report['stages']['risk']['end']<report['stages']['context']['start'],'CUDA order')
    z=np.load(ctx.D/'context.npz');f=pair.families(q)
    v=z['permutation'];ii=np.arange(1360)
    need(np.all(np.sort(v)==ii) and np.all(v[4]%8==ii%8) and np.all(f[v[4]//8]!=f[ii//8]),'swap')
    t=read(ctx.D/'conclusion.json')
    raw=np.load(eff.D/'scores.npy')
    dy=raw[:,eff.idx('alias+'),:11].astype(float)-raw[:,eff.idx('alias-'),:11].astype(float)
    dy=(dy-dy.mean(1,keepdims=True))*.5
    local=np.load(tan.D/'pred.npz')['dy'][2,:,:11]
    match=read(m.D/'conclusion.json');details=lines(m.D)
    decisions=audit.decisions(z['raw'],q)
    need(decisions.tolist()==[v0['prediction'] for v0 in lines(ctx.D)],'endpoint')
    for tag,s0 in pair.SPLITS.items():
        ix=slice(s0.start*8,s0.stop*8)
        d=dy[ix];r=t[tag]['against']
        for i in range(1,8):
            x=z['dy'][i,ix,:11].astype(float)
            fit=1-np.sum((d-x)**2)/np.sum(d*d)
            need(abs(fit-r[ctx.DIR[i]]['simple'][0])<1e-10,'J')
        val=match[tag]
        need(sum(a['assignment']=='correct' for a in details[ix][::8])==val['assign']['linearized']['correct'],'labels')
        scores=(1-((d-local[ix])**2).sum(1)/np.maximum(1e-15,(d*d).sum(1)))
        need(np.allclose(scores,[a['r'] for a in details[ix]]),'rows')
    report.update(first=file_sha(parent),final=file_sha(HERE/'p4486_final.py'),extra_endpoint_choices=decisions.size)
    out=BASE/'complete.json'
    if not out.exists():save(out,report)
    need(read(out)==report,'final')
    print('complete',report['bytes'],file_sha(out))
if __name__=='__main__':main()
