"""Behavior-free primary source test, with fixed comparisons of sublayer clamps."""
from p4542_blocks import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    z=np.load(D/sys.argv[1]/'local/blocks.npz')
    require(np.array_equal(raw,z['raw']) and np.array_equal(ix,z['ix']),'layout')
    ar=z['metrics'].astype(float);rows=[];vs=[]
    for r in [1,0]:
        for o in [0,1]:
            for k,flag in [('primary',raw//8<413),('same',raw//8>=413)]:
                ab=np.flatnonzero((np.arange(len(ix))<2996)&(m['register'][ix]==r)&(m['order'][ix]==o)&flag).reshape(-1,2)
                A=ab[:,0];f=m['family'][ix[A]];ge=m['genus'][ix[A]];agg=group(f,ge)
                mean=ar[:,ab].mean(2)
                for i,scale in enumerate(['raw','unit']):
                    for j,site in enumerate(['diff','post','first']):
                        for l in range(1,5):
                            err,en,proj=mean[l,:,i,j].transpose(2,1,0);e=err[0]
                            if len(set(f[e>0]))<8:continue
                            base=dict(reg=r,order=o,pool=k,n=len(A),genera=len(set(ge)),families=len(set(f)),site=site,scale=scale,hs=l,active=int(sum(e>0)))
                            for a,tag in enumerate(NAMES):
                                row=dict(**base,arm=tag)
                                ratios(row,agg,R=(e-err[a],e),energy=(en[a],e),signed=(proj[a],e))
                                rows.append(row)
                            if l!=4:continue
                            for p in [2,3]:
                                for a in range(p,p+8,2):
                                    for b in range(a+2,p+8,2):
                                        row=dict(**base,earlier=NAMES[a],later=NAMES[b])
                                        ratios(row,agg,excess=(err[a]-err[b],e))
                                        vs.append(row)
    check41(d,'blocks.csv',rows,store);check41(d,'comparisons.csv',vs,store)
    print({r['arm']:round(r['R'],4)for r in rows if r['scale']=='raw'and r['site']=='diff'and r['reg']==1 and r['order']==0 and r['pool']=='primary'and r['hs']==4})
if __name__=='__main__':
    calc(protocol('isolate',SPEC,['blocks','isolate'],[sys.argv[1]]),run)
