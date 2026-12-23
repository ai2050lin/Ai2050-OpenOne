"""P4559. Same-host raw-array, full provenance and alternative-formula checks."""
from p4559_base import *
def run():
    prev()
    tags='middle effects values valuecheck roster retest readout identity'.split()
    success={k:verify(k) for k in tags};checks=Counter();times={};arms={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,atol=1.e-8,rtol=2.e-8),k+str(a)[:55]+' vs '+str(b)[:55]);checks[k]+=1
    for k in tags:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4559 and p['offline']and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            arms[k]=p['design']['arms'];d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==(20 if k=='values'else 40) and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    def weights(a,keep,minf=4):
        counts=Counter(v['genus']for v,z in zip(a,keep)if z)
        if len({v['family']for v,z in zip(a,keep)if z})<minf:return keep/keep.sum()
        return np.array([1/(len(counts)*counts[v['genus']])if z else 0 for v,z in zip(a,keep)])
    def subset(rows,r):
        return weights(rows,np.array([a['part']==r['panel']and(r['kind']=='all'or a['same']==(r['kind']=='same'))and
             (r.get('sample')!='plain'or a['plain'])for a in rows]))
    def cols(r):return dict(both=[0,1],common=[0],scientific=[1],taxon=[0],alias=[1])[r['form']]
    def view(h,r):
        x=h[:,0]-h[:,1]if r['metric']=='contrast'else h.mean(1)
        return x[:,:,cols(r),...]
    def cost(x,w):return w@x.var(-1).mean((1,2))
    raw=p58.field('joint')['score'].astype(float)
    mid=field('middle')['score'].astype(float)
    require(np.array_equal(mid[...,:2,:],raw[...,[1,9],:]),'C R')
    mat=doc();pairs=mat['pairs'];idx=np.array([r['ids']for r in pairs])
    for r in table('effects','paths'):
        w=subset(pairs,r);x=view(mid[idx,...,:11],r);f=view(raw[idx,...,0,:11],r)
        j=arms['middle'].index(r['arm']);k=int(r['direction']=='CtoR');den=cost(x[...,0,:]-x[...,1,:],w)
        eq([r['G'],r['natural']],[1-cost(x[...,j,:]-x[...,k,:],w)/den,1-cost(x[...,j,:]-f,w)/cost(x[...,0,:]-f,w)],'middle')
    val=field('values');pairs=pairs59();idx=np.array([r['ids']for r in pairs]);x=val['score'].astype(float)
    require(np.array_equal(x[...,:2,:],raw[idx,...,:][...,[1,7],:])and val['maxerr'].max()<2.e-4,'values')
    for r in table('valuecheck','results'):
        w=subset(pairs,r);h=view(x[...,:11],r)
        target=h[...,1,:] if r['target']=='exact' else view(raw[idx,...,9 if r['target']=='R'else 0,:11],r)
        j=arms['values'].index(r['arm'])
        eq(r['G'],1-cost(h[...,j,:]-target,w)/cost(h[...,0,:]-target,w),'value')
    bank=read(D/'roster/local/bank.json');s=bank['subjects'];rows=bank['rows'];q=field('retest')
    score=q['score'].astype(float);h=score[...,:11];top=h.argmax(-1);top[(h==h.max(-1,keepdims=True)).sum(-1)>1]=-1
    dose=q['dose'].astype(float)
    for i,j in [(2,6),(6,9)]:require(np.allclose(dose[...,i:j],dose[...,i:i+1],rtol=3e-5,atol=1e-8),'dose')
    for z in rows:
        a,b=rows[z['alias']],rows[z['sham']];i,j=a['owner'],b['owner']
        require(i==z['owner']and z['eligible']==(i!=j)and s[i]['gold']==s[j]['gold'] and s[i]['genus']==s[j]['genus']and
             a['frame']==b['frame']==z['frame']and a['form']==b['form']!=z['form'],'controls')
    valid=field('readout','pairs')
    eq(valid['top'],top,'top')
    arms3=arms['retest']
    choices=read(D/'retest/offline_plan.json')['choices']
    for r in table('readout','behavior'):
        sel=[a for a in s if (a['third'] if r['panel']=='prior12'else a['source']>=0)]
        n=6 if r['panel']=='prior12'else 4
        ix=np.array([a['start']for a in sel])[:,None]+np.arange(n)
        j=arms3.index(r['arm']);gold=np.array([a['gold']for a in sel])
        if r['score']=='palette':ok=top[ix,j]==gold[:,None]
        else:
            x=score[ix,j];ok=np.stack([np.isin(v[:,11],choices[g])&(v[:,13]>v[:,14])for v,g in zip(x,gold)])
        eq([r['correct'],r['allNames']],[ok.sum(),ok.all(1).sum()],'accuracy')
    a=[v for v in s if v['source']>=0];u=valid['u'];v=valid['v'];X=h[valid['idx']]
    for r in table('readout','recovery'):
        contrast=r['kind']=='contrast'
        entries=[a[i]for i in u]if contrast else a
        m=np.ones(len(a),bool)if r['sample']=='all'else valid[r['sample']]
        if contrast and r['sample']!='plain':m=m[u]&m[v]
        w=weights(entries,m,5)
        t=X[u]-X[v]if contrast else X;t=t[:,cols(r)]
        if r['mode']=='focus':t=np.diff(t,axis=2)
        e=np.einsum('ij,i->j',(t-t[...,0:1,:]).var(-1).mean((1,2)),w)
        j=arms3.index(r['arm'])
        eq([r['G'],r['ctx'],r['MvsA']],[1-e[j]/e[1],(e[6]-e[5])/e[1],(e[4]-e[5])/e[1]],'retest')
        if r['alias']!='':eq(r['alias'],(e[10]-e[9])/e[1],'alias')
    ident=field('identity','lookup');chance=ident['chance'];perf=ident['perfect']
    for r in table('identity','multi'):
        keep=(chance>0)&dict(all=True,strict=ident['strict'],Fperfect=perf,other=~perf)[r['sample']]
        w=weights(a,keep,5)
        eq(r['hit'],w@ident[r['tag']+'top'][:,int(r['unit']=='centered')].mean((1,2)),'multi')
    for r in table('identity','pair'):
        m=dict(all=np.ones(len(u),bool),plain=valid['plain'],equal=ident['exact'],equalPlain=valid['plain']&ident['exact'],Fperfect=perf[u]&perf[v])[r['sample']]
        w=weights([a[j]for j in u],m,5)
        eq(r['hit'],w@np.where(abs(ident[r['tag']+'cos'])<1.e-11,.5,ident[r['tag']+'cos']>0).mean(1),'pair')
    out=dict(phase=4559,parent=PREV,success=success,code={p.name:sha(p)for p in sorted(HERE.glob('p4559_*.py'))},tests=dict(checks),runtime=times,offline=True,archived=False,independentNode=False)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
