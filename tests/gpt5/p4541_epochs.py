"""Factorial effects for the three equal 4-block attention windows."""
from p4541_early import *
def run(d,write):
    X=fields('eval');m=X['meta'];raw,ix,u,j,end=roster(X)
    z=np.load(DIR/sys.argv[1]/'local/window.npz')
    ref=np.load(DIR/'early/local/partial.npz')
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'ids')
    for k in ['V28','V30','native','read']:
        require(np.array_equal(z[k][:,[0,7]],ref[k][:,[0,2]]),'controls '+k)
    H=raw//8;valid=np.arange(len(raw))<2996
    rows=[];mix=[];ex=[]
    for mode in ('native','read','V28','V30'):
        y=center(z[mode][...,:11].astype(float))if mode in ('native','read') else unpack(z[mode])
        steps=y-y[:,:1]
        for r in [0,1]:
            for o in [0,1]:
                for pool,key in [('primary',H<413),('same',H>=413)]:
                    ab=np.flatnonzero(valid&key&(m['register'][ix]==r)&(m['order'][ix]==o)).reshape(-1,2)
                    a,b=ab.T;f=m['family'][ix[a]];ge=m['genus'][ix[a]]
                    agg=group(f,ge)
                    base=dict(mode=mode,reg=r,order=o,pool=pool,n=len(a),genera=len(set(ge)),families=len(set(f)))
                    v=steps[ab];T=v[:,:,7];e=sq(T).mean(1)
                    single=v[:,:,1]+v[:,:,2]+v[:,:,4]
                    row={**base}
                    ratios(row,agg,addition=(e-sq(T-single).mean(1),e))
                    mix.append(row)
                    for k in range(8):
                        w=v[:,:,k];rawEffect=sq(T-w).mean(1)
                        row=dict(**base,mask=k)
                        ratios(row,agg,R=(e-rawEffect,e),signed=(dot(T,w).mean(1),e),energy=(sq(w).mean(1),e))
                        if mode in ('native','read'):
                            start=win(y[ab,0]);out=win(y[ab,k]);fin=win(y[ab,7])
                            row.update(changed=int(sum((start!=fin).ravel())),restored=int(((start!=fin)&(out==fin)).sum()),
                                new=int(((start==fin)&(out!=fin)).sum()))
                        else:row.update(changed='',restored='',new='')
                        rows.append(row)
        if mode=='native':
            name=m['qid'][ix]
            a=np.flatnonzero((name==1010)&(name[np.arange(len(ix))^1]==4458))
            require(len(a)==1,'case')
            for n in range(a[0],a[0]+4):
                for k in range(8):ex.append(dict(qid=name[n],mask=k,margin=y[n,k,9]-y[n,k,4],win=win(y[n,k])))
    for nm,items in [('windows',rows),('addition',mix),('example',ex)]:check41(d,nm+'.csv',items,write)
    print([(r['mode'],r['order'],r['mask'],round(r['R'],4))for r in rows if r['pool']=='primary'and r['reg']==1 and r['mode']=='native'])
if __name__=='__main__':
    spec=plan(dict(task='Compare each subset with full hs12 route. Inspect singleton sufficiency and complementary loss, score changes and independent replays. No projected storage inference.'),['bridge','source','route','early','epochs'],[sys.argv[1]])
    cpu(sys.argv[2],spec,run)
