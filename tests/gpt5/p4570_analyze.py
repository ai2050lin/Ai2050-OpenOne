"""Recompute all readouts from immutable local data. No threshold or fit uses a plant label."""
from p4569_analyze import *
from p4570_gpu import ROOT70,H69,ARMS70
from tokenizers import Tokenizer
R=ROOT70/'analysis'
def load(tag):
    root=ROOT70/tag
    d=root/'local'
    check(U/'final.json',H69)
    idx=jsonread(d/'index.json');need(idx['state']=='completed','incomplete')
    check(root/'offline_plan.json',idx['plan'])
    plan=jsonread(root/'offline_plan.json')
    need(plan['design']['arms']==ARMS70 and plan['offline'] and not plan['receipt'] and plan['parent']==H69,'plan')
    for f,h in plan['code'].items():check(Path(__file__).with_name(f),h)
    for f,h in idx['files'].items():check(d/f,h)
    z=np.load(d/'field.npz')
    for f in z.files:need(np.isfinite(z[f]).all(),f)
    need(np.array_equal(z['score'][:,:2],np.load(src/'score.npy')[:,:2]),'replay scores')
    a0=np.load(d/'arms.npy',mmap_mode='r')
    need(np.allclose(a0[:,:2],np.load(src/'arms.npy',mmap_mode='r')[:,:2],atol=1e-5,rtol=1e-6),'replay hs8')
    return d,z,a0
def analyze(tag):
    check_write(ROOT70,512*2**20)
    d,z,states=load(tag)
    own=jsonread(U/'measure/identity.json')
    lens=z['lens']
    ii=np.arange(1336)
    other=k['wrong'][ii//4]*4+ii%4
    need(np.array_equal(z['donors'],np.stack([ii,ii^1,ii^2,other^2,other^1,ii^2],1)),'donor')
    need(np.all((other//4!=ii//4)[k['ok'][ii//4]]) and valid[ii//4,other//4][k['ok'][ii//4]].all(),'sham')
    need(np.array_equal(lens,np.array([r['pos'][5]-17 for r in inputs])),'len')
    delta=z['dose'].astype(float)
    need(np.allclose(delta[:,:,0],np.linalg.norm(z['position'],axis=-1),rtol=1e-4),'norms')
    # slot 0 is reference, 1..12 follow arms 3..14
    ok=(np.abs(delta[:,:,1:]-delta[:,:,:1])<=.03*delta[:,:,:1]).all(0)
    adequate=(delta[:,:,0].max(0)>0)
    def qualify(idx):return (ok[:,np.asarray(idx)-3].all(1)&adequate).reshape(334,4).all(1)&k['ok']
    matched=qualify([6,7,8,9])
    paired=qualify([5,11])
    same=(lens==lens[ii^2]).reshape(334,4).all(1)
    eqw=(lens==lens[other^2]).reshape(334,4).all(1)
    masks={'all':np.ones(334,bool),'raw':k['ok'],'matched':matched,'strict':matched&strict,'equal':matched&same,
        'equalBoth':matched&same&eqw,'focus':paired,'reverse':matched&qualify([14]),'roll':qualify([3,4,10]),
        'multi':(lens.reshape(334,4)>=3).all(1)}
    val=z['score'][:,:,:11].astype(float)
    pred=val.argmax(2)
    pred[(val==val.max(2,keepdims=True)).sum(2)>1]=-1
    v=val-val.mean(2,keepdims=True)
    hit=pred.reshape(334,4,-1)==gold[:,None,None]
    err=((v-v[:,:1])**2).sum(2).reshape(334,4,-1)
    direction=v[:,0]-v[:,1]
    proj=((v-v[:,1:2])*direction[:,None]).sum(2).reshape(334,4,-1)
    base=err[:,:,1]
    gain=base[:,:,None]-err
    need(np.allclose(proj[:,:,0],base),'F')
    print('panels',[(name,int(x.sum()))for name,x in masks.items()],flush=True)
    print('correct',dict(zip(ARMS70,hit.sum((0,1)).tolist())),flush=True)
    # Identical weights for all paired contrasts. Also report the linear projection to check metric non-additivity.
    cn={'TT-WW':{6:1,9:-1},'interaction':{6:1,7:-1,8:-1,9:1},'gate':{6:.5,7:.5,8:-.5,9:-.5},
        'up':{6:.5,7:-.5,8:.5,9:-.5},'focus-control':{5:1,11:-1},'TT-reverse':{6:1,14:-1},
        'own-roll':{2:1,10:-1},'ownG-ownU':{3:1,4:-1},'span-prior':{15:1,16:-1},'span-last':{15:1,17:-1},
        'span-interaction':{15:1,16:-1,17:-1},'write-interaction':{2:1,12:-1,13:-1},
        'KV-K':{20:1,18:-1},'KV-V':{20:1,19:-1},'KV-interaction':{20:1,18:-1,19:-1},
        'KV-prior':{20:1,24:-1},'KV-last':{20:1,25:-1},'KV-final':{20:1,26:-1},'KV-other':{20:1,27:-1},
        'prior-last':{16:1,17:-1},'span-KV':{15:1,20:-1},'span-late':{15:1,28:-1}}
    coeff=np.zeros((30,len(cn)))
    for col,mp in enumerate(cn.values()):
        for h,f in mp.items():coeff[h,col]=f
    mat=np.concatenate([np.eye(30),coeff],axis=1)
    names=ARMS70+list(cn)
    retr=np.stack([score(states[:,j],states[:,0])[0] for j in range(15)],-1)
    stats=[];display={}
    for key,mask in masks.items():
        ids=np.flatnonzero(mask)
        if not len(ids):continue
        avg,boot=weights(tuple(ids))
        for form,ss in [('both',slice(None)),('taxon',slice(0,2)),('alternate',slice(2,4)),('flower',slice(0,4,2)),('leaf',slice(1,4,2))]:
            arr=np.vstack([avg,boot])
            den=arr@base[ids,ss].mean(1)
            if den.min()<=0:continue
            def calc(x):
                r=(arr@x[ids,ss,:].mean(1)@mat)/den[:,None]
                return np.stack([r[0],*np.quantile(r[1:],[.025,.975],axis=0)],1)
            estG=calc(gain);estB=calc(proj)
            count=hit[ids,ss,:].sum((0,1))
            retrieval=avg@retr[ids,ss,:].mean(1)
            nf=len(set(family[ids]));ng=len(set(genus[ids]))
            rows=[]
            for j,arm in enumerate(names):
                item=dict(panel=key,form=form,n=len(ids),families=nf,genera=ng,arm=arm,G=estG[j,0],lo=estG[j,1],hi=estG[j,2],
                    projection=estB[j,0],blo=estB[j,1],bhi=estB[j,2],correct=int(count[j])if j<30 else None,total=hit[ids,ss,0].size,
                    retrieval=float(retrieval[j])if j<15 and key!='all'and key!='multi' else None)
                stats.append(item);rows.append(item)
            if key in ['matched','raw','all','strict','focus','equal','reverse']:display[key+'-'+form]=rows
    R.mkdir(exist_ok=True)
    with (R/'stats.csv').open('w',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=stats[0]);writer.writeheader();writer.writerows(stats)
    np.savez(R/'owners.npz',**masks,err=err,projection=proj,hit=hit,retrieval=retr)
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    rows=[];att=z['attention'];pos=z['position']
    need(att.shape==(12,1336,40,7,4) and (att>=0).all()and (att[...,0]<=1.00001).all() and (att[...,1]<=att[...,0]+1.e-6).all(),'attention')
    with (R/'tiles.bin').open('wb') as f:
        for i,r in enumerate(inputs):
            tokens=r['ids'][18:]
            word=[tok.decode([ix]) for ix in tokens]
            need(len(tokens)==lens[i]+7,'suffix')
            data=pos[:,i].astype('<f4').tobytes()+att[:,i].astype('<f4').tobytes()
            f.write(data)
            rows.append(dict(id=own['owners'][i//4]['id'],name=word[:-7],tail=word[-7:],ids=tokens,sha=hashlib.sha256(data).hexdigest(),
                pred=pred[i].tolist(),err=err[i//4,i%4].tolist(),match=bool(matched[i//4]),wrong=own['owners'][i//4]['wrong']))
    save(R/'atlas.json',dict(schema='cross.v1',phase=4570,snapshot=own['snapshot'],arms=ARMS70,source=sha(d/'index.json'),rows=rows,panels=display))
    save(R/'index.json',dict(data=sha(d/'index.json'),tag=tag,code=sha(Path(__file__)),files={n:sha(R/n)for n in ['atlas.json','stats.csv','owners.npz','tiles.bin']}))
    print(sha(R/'atlas.json'),(R/'atlas.json').stat().st_size)
if __name__=='__main__':analyze(sys.argv[-1])
