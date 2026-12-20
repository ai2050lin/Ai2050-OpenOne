"""Same-color two-species two-name factorial. Frozen early vs late addresses applied across all positions."""
from contextlib import ExitStack
import p4473_alias as alias
import p4473_knock as g
from p4473_knock import (ky,BASE,read,save,need,src,execute,make,validate_plan,b,parent,file_sha,LS,np,
      n,check_write,interval,lines,threadpool_limits,floats,identities,natural,HUES)
ROOT=BASE/'late';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='56496176be58ac6dc5273f16c5661411dc9980ccab11d993638b2fe5c96058f2'
KNOCK='a07b3c973c2f3bec4ae1689d818310e9f702dc349cdc648a7de2df358a21cce3'
KINDS=['E64','L64','L512','L64ex']
ARMS=['base']+[k+u for k in KINDS for u in ('self','cross','peer','peerCross')]+['R64','u9998','u9999']
N=len(ARMS)
RULE=('Post P4473 recognition, selected 40 disjoint dyads of correct same-color same-frame same-order taxa, '
 'within and across plants zero shared common-to-scientific name tokens. Apply every one of 4 single-prompt '
 'masks to every question in dyad. E64 frozen early source, L64/L512 frozen B34 standardized final products '
 'from one source only. L64ex next ranked replacement when 9998 removed. Intervene at every position in '
 'B34 or early three blocks; no query gate, no weight write. Compare random and isolated 9998 + adjacent '
 'ablation, baseline parity and saved E64 where applicable. Primary first-token effect wrong-word rate and '
 'original color margin loss, own alias mask minus other alias mask per query, grouped by dyad. Need >=.10 '
 'excess errors, >=.5 margin, 95% lower>0 each for L64, both common-to-latin and reverse point estimates positive '
 'and >=.05 absolute excess error advantage over E64 for transfer, >=20 dyads. Score spill<=.05 separately. '
 'Also same-name and excluding U9998. Nonselective high damage fails. Dyad 4000 bootstrap seed 4473. '
 'No assertion of editability or blind replication. CUDA 11 GiB RAM 9GiB disk 2GiB 1800 s.')
def design():
    q=ky.data();rows=q['cases'];_,own,_=identities(rows)
    pairs=read(alias.D/'pairs.json')['pairs']
    indices=[u for i,j in pairs for u in [int(own[i]),i,int(own[j]),j]]
    q=dict(design=q['design'],snapshot=q['snapshot'],cases=[rows[i] for i in indices])
    s=dict(ids=indices,alias=REF,knock=KNOCK,seed=4440,arms=ARMS)
    return make(__file__,'late','P4473 相同花色与两套名称的全位置消融，复核 B34 跨名称因果性',
        'B34 能辨认别名的单元也能选择性损伤别名答案。',
        '40 个四题组交叉屏蔽真实下投影输入，在颜色和模板相同的另一物种上对照。',RULE,q,s,
        ['p4473_material.py','p4473_keys.py','p4473_alias.py','p4473_knock.py'],True,list(range(41)),
        'All positions at B5/9/11 vs B34 native down_proj inputs. First decision only.')
def prior():
    need(file_sha(alias.D/'index.json')==REF and file_sha(g.D/'index.json')==KNOCK,'reference')
    b.prior(alias);b.prior(g);g.prior()
def maskset(l,s):
    ids=s['ids'];result={}
    if l!=34:
        main=np.load(ky.D/f'keys{l}.npz')['S'][ids,:64]
        for i in range(4):result[1+i]=main[np.arange(len(ids))^i]
    else:
        top=np.load(alias.D/'late_keys.npy')[ids]
        no=np.stack([u[u!=9998][:64] for u in top])
        for k,v in [(5,top[:,:64]),(9,top),(13,no)]:
            for i in range(4):result[k+i]=v[np.arange(len(ids))^i]
        for k,vec in [(17,np.random.default_rng(4473).permutation(n.DIM)[:64]),(18,[9998]),(19,[9999])]:
            result[k]=np.tile(vec,(len(ids),1))
    return result
def run(q,s):
    t,old,log=n.runner(D,1800,11)
    rows=q['cases'];size=len(rows)
    need(size==160 and size%8==0,'eligibility')
    prior_z=alias.saved(ky.data()['cases'])[s['ids']]
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,size,8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            hs=[];units=[];full=[]
            if l%4==0:check_write(D,2**29)
            active=l in LS or l==34
            if active:
                pick=maskset(l,s)
                np.savez(D/f'columns{l}.npz',**{ARMS[i]:v for i,v in pick.items()})
                ix={k:t.from_numpy(v.astype(np.int64)).cuda() for k,v in pick.items()}
            with net.block(l) as layer:
                for j,(attention,rot) in enumerate(meta):
                    X=fields[j];cut=slice(8*j,8*j+8)
                    if l==5:X=[X[0]]*5
                    if l==34:X=X+[X[0]]*(N-len(X))
                    track=[]
                    def patch(_,args):
                        x=args[0]
                        if k in ix:x.scatter_(2,ix[k][cut,None,:].expand(-1,x.shape[1],-1),0)
                        if l==34:
                            track.append(x[:,-1,9998].clone())
                            if k==0:full.append(x[:,-1].clone())
                        return (x,)
                    with ExitStack() as hooks:
                        if active:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(patch))
                        for k,x in enumerate(X):X[k]=old.apply(layer,x,attention,rot)
                    fields[j]=X
                    if l==34:units.append(t.stack(track,1))
                    if l in (11,33,34,39):hs.append(t.stack([x[:,-1] for x in X],1))
            if active:del ix
            if hs:np.save(D/f'last{l+1}.npy',old.bits(t.cat(hs)))
            if l==34:
                need(np.array_equal(t.cat(full).float().cpu().numpy(),prior_z),'full B34')
                np.save(D/'units.npy',old.bits(t.cat(units)))
            log('B'+str(l),l+1,41)
        out=t.cat(hs);scores=[];del fields
        for x in out.transpose(0,1):
            parts=[]
            for v in x.split(64):
                y=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float()
                vals,idx=y.topk(2,1)
                colors=t.stack([t.logsumexp(y[:,j],1) for j in q['design']['choices']],1)
                parts.append(t.cat([colors,idx,vals,t.logsumexp(y,1,keepdim=True)],1))
            scores.append(t.cat(parts).cpu().numpy())
        np.save(D/'scores.npy',np.stack(scores,1));log('done',41,41)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];ids=s['ids'];L=len(rows)
    raw=np.load(D/'scores.npy')
    need(np.array_equal(raw[:,0,:15],natural(rows)[:,:15]) and np.isfinite(raw).all(),'base')
    base=np.load(g.D/'scores.npy')[ids];tag=np.arange(L)%2
    check=raw[np.arange(L),1+tag,:15]
    need(np.array_equal(check,base[:,1,:15]),'early parity')
    need(all(x['name']==('scientific' if tag[i] else 'common') for i,x in enumerate(rows)),'names')
    units=floats(np.load(D/'units.npy'))
    for l in LS+[34]:
        archive=np.load(D/f'columns{l}.npz')
        for i,pick in maskset(l,s).items():
            need(np.array_equal(archive[ARMS[i]],pick),'columns')
            if l==34:
                zero=(pick==9998).any(axis=1)
                need(np.array_equal(units[:,i],np.where(zero,0,units[:,0])),'late post mask')
    for l in [12,34,35,40]:
        need(np.array_equal(np.load(D/f'last{l}.npy')[:,0],natural(rows,l)[:,3]),'parity')
    y=np.array([x['gold'] for x in rows])
    pred=b.color(raw.reshape(-1,16),q).reshape(L,N)
    bad=(pred!=y[:,None]).astype(float)
    need(not bad[:,0].any(),'correct')
    margins=g.margins(raw,y);loss=margins[:,:1]-margins
    report={};stats=[];table=[]
    dyad=np.arange(L)//4
    for name,mask in [('all',tag>=0),('toCommon',tag==0),('toScientific',tag==1)]:
        dest=report[name]={}
        for i,label in enumerate(ARMS):
            v=dest[label]=dict(group=name,arm=label,n=int(sum(mask)),damage=int(sum(bad[mask,i])),
               margin_loss=float(loss[mask,i].mean()),excess=None,lo=None,hi=None,diff=None,low=None,high=None)
            if label.endswith('self') or label.endswith('cross'):
                v['excess'],v['lo'],v['hi']=interval(bad[mask,i]-bad[mask,i+2],dyad[mask])
                v['diff'],v['low'],v['high']=interval(loss[mask,i]-loss[mask,i+2],dyad[mask])
            stats.append(v)
    report['gain']=interval(bad[:,6]-bad[:,8]-bad[:,2]+bad[:,4],dyad)
    v=report['all']['L64cross']
    report['transfer']=bool(L>=80 and v['excess']>=.10 and v['lo']>0 and v['diff']>=.5 and v['low']>0
          and report['gain'][0]>=.05 and all(report[d]['L64cross']['excess']>0 for d in ['toCommon','toScientific']))
    report['protected']=bool(bad[:,8].mean()<=.05)
    report['includes9998']=int(sum((maskset(34,s)[5]==9998).any(1)))
    for i,x in enumerate(rows):
        table.append(dict(case_id=x['case_id'],source=ids[i],dyad=i//4,gold=x['gold'],name=x['name'],
          first=pred[i].tolist(),margin=margins[i].tolist(),z=units[i].tolist()))
    return report,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
