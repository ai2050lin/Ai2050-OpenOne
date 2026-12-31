"""Trace the 15 upstream blocks, retaining each of 480 native head projections.
Projection identity is not an independent causal intervention on a whole upstream block."""
import p4782_stats as d
from p4782_stats import *
def trace(start,vec):
    p=np.load(part(start));r=np.arange(256)
    w=p['cueAtt'][0].astype(float);inv=p['inv'][:,:,0].astype(float);v=p['cueV'].astype(float)
    adds=p['adds'].astype(float);hs=p['heads'].astype(float)
    out={}
    for name,bit in [('topic',1),('rule',2),('role',8)]:
        u=r^bit
        true=np.einsum('nt,ntd->nd',w,v[u]-v)
        projected=np.einsum('nt,nltd->nld',w*inv,adds[u]-adds)
        scale=np.einsum('nt,ntd->nd',w*(inv[u]-inv),adds[u].sum(1))
        full=np.concatenate([projected,scale[:,None]],1)
        head=np.einsum('nt,nlth->nlh',w*inv,hs[u]-hs)
        delta(full.sum(1),true,.0001);delta(head.sum(-1),projected[:,1::2]@vec,.0001)
        delta(p['act8'][j(name)]-p['act8'][0],true,.0001)
        out[name]=dict(head=head,raw=full@vec,mag=np.linalg.norm(full,axis=-1),
            energy=(full*true[:,None]).sum(-1),norm=(true**2).sum(-1))
    return out
def main():
    d.load();vec=basis()['8'];layers=[];hh=[];sel=[];windows=[]
    raw=[trace(z,vec)for z in range(0,N,256)]
    for name in ['topic','rule','role']:
        x={k:np.concatenate([v[name][k]for v in raw])for k in raw[0][name]}
        for has in [1,0]:
          for code in [False,True]:
            group=('demo_'if has else'bare_')+('code' if code else 'word')
            mask=d.valid&(examples==has)&((fmt>=2)==code)
            i=a[mask];training=a[mask&(slot<32)];test=a[mask&(slot>=32)]
            # Orient by lower-to-title, first-to-second code, sports-to-weather, letter-to-role.
            sign=1-2*(mode if name=='role'else topic if name=='topic'else (idx%2 if code else fmt))
            q=x['head']*sign[:,None,None]
            b=x['raw']*sign[:,None]
            den=x['norm'][i].sum()
            assert abs(x['energy'][i].sum()/den-1)<.0005
            for t in range(32):
                label='embedding'if t==0 else 'scale'if t==31 else ('B'+str((t-1)//2)+('A'if t%2 else 'M'))
                layers.append(dict(group=group,swap=name,source=label,share=x['energy'][i,t].sum()/den,
                   magnitude=x['mag'][i,t].mean(),signed=b[i,t].mean(),meanAbs=abs(b[i,t]).mean()))
            if name!='role':
                for part0,s in [('E',[0]),('A0',range(1,17,2)),('M0',range(2,17,2)),('A8',range(17,31,2)),('M8',range(18,31,2)),('scale',[31])]:
                    arm=j(name+part0)
                    target=(d.sem if not code and name=='topic'else d.main)
                    shift=ci(target[:,arm]-target[:,0],i)
                    windows.append(dict(group=group,swap=name,part=part0,share=x['energy'][i][:,s].sum()/den,
                      deltaMargin=shift[0],lo=shift[1],hi=shift[2],absUp=abs(d.U[i,arm]-d.U[i,0]).mean(),correct=d.hit[i,arm].sum()))
            disc=q[training].mean(0);best=np.unravel_index(abs(disc).argmax(),disc.shape)
            for l in range(15):
              for h in range(32):
                rec=dict(group=group,swap=name,block=l,head=h,discovery=disc[l,h],replicate=q[test,l,h].mean(),
                    discAbs=abs(q[training,l,h]).mean(),repAbs=abs(q[test,l,h]).mean())
                hh.append(rec)
                if (l,h)==best:
                    interval=ci(q[:,l,h],test,3)
                    sel.append(dict(rec,lo=interval[1],hi=interval[2],
                       signMatch=bool(min(interval[1]*disc[l,h],interval[2]*disc[l,h])>0)))
    for path,rows0 in [('headScan',hh),('candidates',sel),('layers',layers),('windows',windows)]:table(path+'.csv',rows0)
    print(len(hh),len(windows),[(r['group'],r['swap'],r['block'],r['head'],r['signMatch'])for r in sel])
if __name__=='__main__':main()
