"""P4459. Frozen exposed-material prediction, then new controlled interventions. No registry."""
import traceback
import p4458_run as a
import p4458_route as t
import p4458_verify as audit
from p4458_route import (Path,src,read,save,need,file_sha,digest,check_write,cap,host,parent,np,
    f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,TRAIN,INDICES,TARGET,strength)
ROOT=a.BASE/'p4459'
D=ROOT/'local'
PF=ROOT/'preflight.json'
HERE=Path(__file__).resolve().parent
PARENT='f2edbc621def41a12cf83a0c6be8f193e846a191411061529ef8362cb60516d3'
FRAME=dict(old0=TRAIN[0],old1=TRAIN[1],**INDICES)
SOURCE=a.prev.D/'discovery'
OLD={'000':'00','111':'11','110':'10','001':'01'}
BITS=['000','111','110','001','010','101','100','011']
GROUPS=['first','sixteen','size','withZ']
ARMS=BITS+[g+k for g in GROUPS for k in ('_in','_out')]
RULE=('P4459 local prediction using published-on-node exposed P4458 fields. Never new lockbox or independent '
 'evidence. Part swap within noun/order/wording at B33 last MLP products. Align all long frame pairs on '
 'noun, order, ordered strict original distinct hues, then show restricted overlap within factor 1.5 of '
 'both baseline gap and L2 B34 post-attention displacement. Require >=20 names to interpret a matched contrast. '
 'Rank B34 single units except 9998 on separate 24 discovery names, two old frames only without evaluation '
 'outcomes: RMS natural inside-outside product contrast times RMS centered across hues of mean raw '
 'token readout through each down column, using fixed inverse median discovery final RMS. Select top 1, '
 '16, top 16 by RMS times column norm, 16 plus Z. Equal count is not equal dose. No rescaling. '
 'Compute predictions before intervention at B34 using actual pre/post-intervention native state on input '
 'to the down projection, skip component, weights and fixed common scale, added to unperturbed raw logits. '
 'No future treatment output as feature. Save projections for both masks and complements. Contrast with '
 'zero, Z=9998, uniform white shift (constant on all white logits, sign by position, magnitude fitted to '
 'the 24 discovery white margin inside minus outside). Report held-family errors, full-panel M changes, '
 'originally distinct colour D changes, and same-white pair differences. Require forecast D change RMSE '
 'at least 10 percent below the best of zero, Z and uniform per long frame, each separately. '
 'No posterior tuning or new GPU. '
 'CPU 900s, free 8 GiB, disk 1GiB, no registration or upload.')

def verify():
    need(file_sha(t.ROOT/'verification.json')==PARENT,'parent')
    ref=read(t.ROOT/'verification.json')
    need(ref['runs']==[audit.manifest(m) for m in [a,audit.f,t.x,t]],'inventory')
    a.verify_data()

def design():
    need(file_sha(t.ROOT/'verification.json')==PARENT,'parent')
    p,q=t.design()
    items=read(SOURCE/'questions.json')
    need(len(items)==192 and all(r['role']==i%2 and (r['noun'],r['order'],r['form'])==
        tuple(items[i^1][k] for k in ['noun','order','form']) for i,r in enumerate(items)),'discovery')
    names={v['noun'] for v in items}
    need(len(names)==24 and not names&{r['noun'] for r in q['cases']},'split')
    scripts=p['analysis']['selection']['scripts'].copy()
    for path in [Path(__file__),HERE/'p4459_predict.py',Path(audit.__file__)]:
        scripts[path.name]=file_sha(path)
    p.update(title='P4459 对齐内外原色并从 B34 参数预报颜色干预',
        objective='分开同一对象的问法差异和样本构成，用固定读出预测 9998 之外的路径。',
        hypothesis='固定尺度的原生路径可在各长问法中比统一白色调分及 9998 更好预测内外色差变化。',
        alternatives='末层放大和旋转、模板构成变化、整体白偏好。',criteria=RULE,
        principle='按物名次序和有序原色配对。由发现组冻结单元和末层共同尺度，先预报再测。',
        analysis=dict(method_version='p4459-route-prediction-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=PARENT,scripts=scripts,arms=ARMS,discovery=digest(items),environment=digest(runtime_identity())),
          required_artifact_roles=['case_results']))
    need(validate_plan(p)[0]==validate_plan(read(t.PLAN))[0],'identity')
    return p,q

def basis(q):
    import torch
    from safetensors import safe_open
    md=parent.MDL
    need(file_sha(md/'model.safetensors.index.json')==q['snapshot']['hashes']['model.safetensors.index.json'],'metadata')
    index=read(md/'model.safetensors.index.json')['weight_map']
    def take(name,ids=None):
        shard=index[name]
        if shard not in hashes:
            hashes[shard]=file_sha(md/shard)
            need(hashes[shard]==q['snapshot']['hashes'][shard],'shard')
        with safe_open(str(md/shard),framework='pt',device='cpu') as f:
            v=f.get_tensor(name) if ids is None else torch.stack([f.get_slice(name)[i:i+1][0] for i in ids])
            need(v.dtype==torch.bfloat16,'BF16')
            return v.double().numpy()
    hashes={}
    ids=sum(q['design']['choices'],[])
    head=take('lm_head.weight',ids)*take('model.norm.weight')
    down=take('model.layers.34.mlp.down_proj.weight').T
    with np.load(SOURCE/'base.npz') as z:
        y=f64(z['states'][-1])
        scale=1/np.median(np.sqrt(np.mean(y*y,axis=1)+1e-6))
        m=margin(z['raw'].astype(float),q)
        white=float(np.mean(m[1::2]-m[::2]))
    head*=scale
    coeff=down@head.T
    vals=np.stack([coeff[:,[ids.index(i) for i in hue]].mean(1) for hue in q['design']['choices']],axis=1)
    with np.load(SOURCE/'natural_b34.npz') as z:
        x=f64(z['product'][0])
        spread=np.sqrt(np.mean((x[::2]-x[1::2])**2,0))
    power=np.std(vals,axis=1)*spread
    size=np.linalg.norm(down,axis=1)*spread
    def top(r):
        rank=np.argsort(-r,kind='stable')
        return rank[rank!=TARGET][:16].tolist()
    idx=top(power)
    sel=dict(first=idx[:1],sixteen=idx,size=top(size),withZ=idx+[TARGET])
    return dict(scale=float(scale),white=white,sets=sel,hashes=hashes),dict(head=head,coeff=coeff,spread=spread,
                power=power,size=size,axis=vals,down_norm=np.linalg.norm(down,axis=1))

def field(name,source):
    with np.load(source/'natural_b34.npz') as f,np.load(t.D/(name+'_swap_b34.npz')) as g:
        return {key:f64(g[key][0])-f64(f[key][0]) for key in ['post','write','product']}

def base(q):
    c=[t.load_data(panel,'00') for panel in PANELS]
    return np.concatenate([v['raw'] for v in c]).astype(float),np.concatenate([color(v['scores'],q) for v in c])

def gaps(logits,q,y):
    ids=sum(q['design']['choices'],[])
    s=np.stack([logits[:,[ids.index(i) for i in grp]].max(1) for grp in q['design']['choices']],axis=1)
    return strength(s,y[::2],y[1::2])

def valid_pairs(y):
    return (y[::2]>=0)&(y[1::2]>=0)&(y[::2]!=y[1::2])

def apply_all(q,visit):
    if visit=='save':
        sel,w=basis(q)
        save(D/'selection.json',sel)
        np.savez(D/'basis.npz',**w)
    else:
        sel=read(D/'selection.json')
        with np.load(D/'basis.npz') as f:w={k:f[k] for k in f}
        for k,v in sel['hashes'].items():need(v==q['snapshot']['hashes'][k],'weight identity')
    raw,y=base(q)
    ids=sum(q['design']['choices'],[])
    white=q['design']['choices'][q['design']['colors'].index('white')]
    effect={k:[] for k in ARMS}
    norms=[]
    rounding=[]
    for name,path,n in PANELS:
        maps=field(name,path)
        prod=maps['product']
        r=maps['post']@w['head'].T
        z=prod[:,[TARGET]]@w['coeff'][[TARGET]]
        full=prod@w['coeff']
        o=full-z
        rounding.append(full-maps['write']@w['head'].T)
        norms.extend(np.linalg.norm(maps['post'],axis=1))
        for k in BITS:effect[k].append(sum(int(b)*v for b,v in zip(k,[r,o,z])))
        for g,units in sel['sets'].items():
            partial=prod[:,units]@w['coeff'][units]
            effect[g+'_in'].append(partial)
            effect[g+'_out'].append(r+full-partial)
    score={k:raw+np.concatenate(v) for k,v in effect.items()}
    score['uniform']=raw+np.where(np.arange(len(raw))%2==0,1.,-1.)[:,None]*sel['white']*np.isin(ids,white)
    score['uniformZ']=raw+np.where(np.isin(ids,white),
          np.mean((score['001']-raw)[:,np.isin(ids,white)],axis=1,keepdims=True),0.)
    data=dict(y=y,raw=raw,norm=np.asarray(norms),rounding=np.concatenate(rounding))
    for k,v in score.items():
        data['M'+k]=margin(v,q)
        data['D'+k]=gaps(v,q,y)
        data['raw'+k]=v
    if visit=='save':np.savez(D/'forecast.npz',**data)
    with np.load(D/'forecast.npz') as f:
        need(set(data)==set(f.files) and all(np.array_equal(v,f[k]) for k,v in data.items()),'frozen predictions')
    return data,sel

def main(args):
    import p4459_predict as analysis
    check_write(ROOT,2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify()
    need(min(parent.ram())>8*2**30,'memory')
    def compute(first):
        data,sel=apply_all(q,'save' if first else 'read')
        host.write(D,*analysis.score(q,data,sel),first=first)
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            compute(True)
            need(design()[0]==p,'plan')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'files')
    if args.action=='verify':compute(False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
