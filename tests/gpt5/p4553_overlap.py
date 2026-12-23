"""Do the same role and the same owner reuse identical causal products?"""
from p4553_base import *
from p4553_identity import rank
from p4553_relative import strata
from p4553_signal import sets53,tri
def run(d,store):
    bank=roster53()['bank'];docs=read(D/'natural/local/inputs.json')
    n=len(bank);m=np.load(D/'identity/local/identity.npz');masks=strata(bank,m['full'])
    fam=np.array([x['family']for x in bank]);gen=np.array([x['genus']for x in bank])
    groups=[np.flatnonzero(gen==v)for v in sorted(set(gen))]
    z=np.load(D/'stamp/local/response.npz');a=np.load(D/'edge/local/field.npz')
    sel=read(D/'edge/local/sample.json');items=[docs['test'][i]for i in sel]
    idx=np.load(D/'signal/local/selection.npz')['ids'][sel]
    commonLast=np.array([bank[i]['tokens'][2][-1]==bank[j]['tokens'][2][-1]for i,j in idx])
    strict=np.array([v['plain']and all(not tri(x.split()[-1])&tri(y.split()[-1])for x,y,_ in v['names'])for v in items])
    sets=[s for s in sets53(items)if s[0]['group']in ['all','changedSame','plain']]
    for k,y in [('end',commonLast),('strict',strict),('strictSame',strict&np.array([x['same']for x in items]))]:
        v=[items[i]for i in np.flatnonzero(y)]
        if v:sets.append((dict(group=k,**meta49(v)),y,group49(v)))
    # Pairwise intersections. Ties at the 256th element use the saved topk convention.
    def overlap(x,y):
        x,y=np.broadcast_arrays(x,y)
        shape=x.shape
        out=[]
        for b,c in zip(np.array_split(x.reshape(-1,256),8),np.array_split(y.reshape(-1,256),8)):
            tmp=np.zeros((len(b),17408),bool);ii=np.arange(len(b))[:,None];tmp[ii,b]=True
            out.append(tmp[ii,c].mean(1))
        return np.concatenate(out).reshape(shape[:-1])
    ranks=[];rows=[];raw={}
    for l in [0,1]:
        for key in ['terminal','mean']:
            v=z[key+str(l)];j=0;success=np.zeros(n,bool);score=np.zeros(n)
            for ix in groups:
                w=len(ix);end=j+(w*6)**2
                block=v[j:end].reshape(w,3,2,w,3,2);j=end
                hits=[]
                for p,r in [(0,1),(0,2),(1,2)]:
                    h=block[:,p,:,:,r,:].transpose(0,2,1,3)
                    al=np.ones((w,w),bool)
                    f,fi=rank(h,al);b,bi=rank(h.transpose(1,0,3,2),al)
                    hits.append(np.diag(f&b.T));score[ix]+=(fi.diagonal()+bi.diagonal())/6.
                success[ix]=np.all(hits,0)
            raw[key+str(l)]=np.stack([score,success])
            for tag,inc in masks.items():
                entry=dict(group=tag,part=key,block=l,n=int(inc.sum()),passed=int(success[inc].sum()))
                ranks.append(summary49(entry,group(fam[inc],gen[inc]),dict(rate=score[inc],vsInput=score[inc]-m['fullmeanrate'][0,inc],chance=1/m['full'][inc])))
        coord=a['coord'+str(l)];end=coord[:,1]==coord[:,3]
        require(end.sum()==8*len(items),'terminal count')
        for mode in ['unit','oracle']:
            s=mode+str(l)
            one=z[s].reshape(n,3,2,256)[idx]
            many=a[s][end].reshape(-1,2,2,2,256)
            stable=overlap(many[:,0],many[:,1]).mean((1,2))
            other=overlap(many[:,0],many[:,1,:,::-1]).mean((1,2))
            order=overlap(many[:,:,0],many[:,:,1]).mean((1,2))
            frame=overlap(one[:,:,2,0],one[:,:,2,1]).mean(1)
            listFree=overlap(many,one[:,None,None,:,2,0,:]).mean((1,2,3))
            def alias(y):
                return overlap(one[:,:,2,None,:,None,:],y[:,:,:2,None,:,:]).mean((1,2,3,4))
            right=alias(one);wrong=alias(one[:,::-1])
            vals=dict(context=stable,other=other,contextGap=stable-other,order=order,frame=frame,alone=listFree,
                      alias=right,wrong=wrong,gap=right-wrong,win=score49(right-wrong))
            raw[s]=np.stack(list(vals.values()))
            for tag,inc,agg in sets:
                rows.append(summary49(dict(**tag,block=l,method=mode),agg,{k:u[inc]for k,u in vals.items()}))
    check41(d,'ranks.csv',ranks,store);check41(d,'overlap.csv',rows,store)
    pack(d,'overlap.npz',raw,store)
    print('groups',len(rows),len(ranks))
if __name__=='__main__':
    calc(protocol('overlap',dict(SPEC53,analysis='Terminal 256-set intersection divided by 256. context=different short list forms same target; other=opposite target; frame=two isolated same name; alone=single vs list; alias vs wrong subject averages both current and historical and both frames. Separate actual cut top products and predicted. No pooling across blocks.'),['signal','natural','identity','relative','overlap'],['edge','natural','stamp','identity','signal']),run)
