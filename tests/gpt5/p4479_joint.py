"""Diagnostic only: same frozen part/alias readouts and cross-family white-score alternatives."""
import p4479_causal as flow
from p4479_causal import (gpu,I,ARMS,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,
    check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center)
ROOT=BASE/'joint';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f70e63fad6efd4512a559a76a8ca7feccb52b2bc553985a44f80f1b82d854710'
TR='c5a4e537446f59e96a44677225f943b1fca4aa6faf9c9b95de3b27b5d1c85c82'
RULE=('Exploratory P4479. No new forward. On the original N and NZ, Y=NZ-N centered 11 color score repair, dz=z0-zN. '
 'Decompose algebraic product into gate and up differences via symmetric midpoint; test restoration and role of '
 'a fixed white bias vs constant all-color vector and dz times a shared vector, each fit only on four other '
 'family folds. Compare squared error / energy, direction, first changes on the closed panel only, primary '
 'original strict correct flowers; distinguish from open-vocabulary. Mechanism control uses measured dz after '
 'blocking and cannot count as a pre-intervention forecast. Also evaluate full P4478 StepHZ guards end to end '
 'under original automatic, supervised simple, multi, foldwise one-to-one, fixed and pilot-mean P. Each assignment '
 'separately solved with just one fold model on the full anonymous matrix; no mixed-fold assignment. Report '
 'both-frame, stable, novel reject and per-condition counts, no confirmation. CPU 1GiB 1200s.')
def design():
    return make(__file__,'joint','P4479 同一白色调分能否解释第 9998 恢复，以及两批同色选择的实际交集',
      '单元可能只做白色通用调分。部位校准能否同时改善按科排除的自动定位仍要单独计算。',
      '五折跨科拟合固定补偿和按实际单元变化调制的补偿。把已冻结方向与每折匹配接回两批全部保护问题。',
      RULE,dataset(sent),dict(parent=REF,trace=TR,seed=4475,field=digest(dataset(fresh))),
      pred.EXTRA+['p4479_predict.py','p4479_cuda.py','p4479_causal.py'],False,[28,30,34,40],
      'N and NZ first step. Exposed field and sentence sets. No new prompts.')
def prior():
    need(file_sha(flow.D/'index.json')==REF and file_sha(t0.D/'index.json')==TR,'identity')
    for m in [t0,flow,ctl]:b.prior(m)
def mappings():
    original=ctl.controls()
    out={k:original[k] for k in ['supplied','auto','assign']}
    vals=np.load(t0.D/'scores.npz');coeff=np.load(t0.D/'weights.npz')
    x=np.load(t0.D/'features.npz');keys=read(t0.D/'columns.json')
    a,ix,jx=t0.rows0(dataset(fresh))
    folds=np.array([t0.fold(v['family']) for v in a[:1360:4]])
    order=np.random.default_rng(4479).permutation(340)
    for tag in ['simple','multi']:
        out[tag]=vals[tag][:340].argmax(1)
        M=np.stack([x[k][:340] for k in keys[tag]],-1)
        target=np.full(340,-1)
        for f in range(5):
            t=folds!=f;test=~t
            train=M[t][:,t];w=coeff[tag][f]
            V=((M-train.mean((0,1)))/np.maximum(train.std((0,1)),1e-9))@w[:-1]+w[-1]
            need(abs(V[test]-vals[tag][:340][test]).max()<1.e-6,'fold')
            i,c=ctl.linear_sum_assignment(V[:,order],maximize=True);candidate=order[c]
            target[test]=candidate[test]
        need((target>=0).all(),'mapping')
        out[tag+'Assign']=target
    return out
def interventions(q):
    raw=np.load(flow.D/'scores.npy');y=center(raw)
    N=I['N'];NZ=I['NZ'];w=HUES.index('white');axis=np.eye(11)[w]-1/11
    x=np.load(flow.D/'block34.npz');g,u,z=[f64(x[k]) for k in ['gate','up','z']]
    act=g/(1+np.exp(-g))
    gate=(act[:,0]-act[:,N])*(u[:,0]+u[:,N])/2
    up=(u[:,0]-u[:,N])*(act[:,0]+act[:,N])/2
    dz=z[:,0]-z[:,N];R=y[:,NZ]-y[:,N]
    folds=np.array([t0.fold(v['family']) for v in q['cases']])
    V=np.zeros((len(R),4,11))
    for k in np.unique(folds):
        train=folds!=k;test=~train
        a=R[train].mean(0);b0=dz[train]@R[train]/(dz[train]@dz[train])
        V[test,0]=(a@axis)/(axis@axis)*axis
        V[test,1]=a
        V[test,2]=dz[test,None]*(b0@axis)/(axis@axis)*axis
        V[test,3]=dz[test,None]*b0
    return dict(pred=V,R=R,gate=gate,up=up,dz=dz)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,1200);log('start',0,4)
    maps=mappings();np.savez(D/'aliases.npz',**maps)
    np.savez(D/'repair.npz',**interventions(q));log('unit',1,4)
    names=read(lock.D/'names.json')
    organs=np.load(t0.D/'organ.npz')
    for j,(mod,k) in enumerate([(fresh,'field'),(sent,'sentence')]):
        raw={tag:np.load(ctl.D/f'{tag}.npy')@ctl.state(mod.D,tag).T for tag in ['H','Z']}
        roster=dataset(mod)['cases'];flower=np.array([v['field']=='flower' for v in roster])
        query=np.array([v['taxon'] for v in roster])
        ix=np.array([names.index(v['taxon']) for v in roster if v['set']=='main' and v['field']=='flower' and v['name']=='taxon' and v['order']=='PN'])
        own=(np.array(names)[ix,None]==query)&flower
        gate=organs[k]>=.5
        stats={}
        for tag,sel in maps.items():
            scores=np.minimum(*(ctl.decompose(raw[z],ix,sel) for z in ['H','Z']))
            pred0=scores>=.5
            for a,rule in enumerate(['origin','pilot','oracle']):
                choose=gate[:,a] if a<2 else flower
                final=pred0&choose
                stats[tag+'_'+rule]=np.stack([(final&own).sum(1),(final&(~own)&flower).sum(1),(final&~flower).sum(1),
                        (final==own).all(1)],1)
        np.savez(D/(k+'.npz'),ix=ix,**stats);log(k,j+2,4)
    log('done',4,4)
def total(x):return (x*x).sum(1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    v=dict(np.load(D/'repair.npz'));y=center(np.load(flow.D/'scores.npy'))
    N=I['N'];nz=I['NZ'];R=v['R'];dz=v['dz']
    norm=total(R);en=dz*dz
    fam=np.array([u['family'] for u in q['cases']])
    strict=np.array([x['strict_flower'] for x in lines(flow.D)])
    original=y[:,0].argmax(1);est=y[:,N].argmax(1);actual=y[:,nz].argmax(1)
    white=HUES.index('white');answer=np.array([v['gold'] for v in q['cases']])
    eligible=(y[:,0]==y[:,0].max(1,keepdims=True)).sum(1)==1
    report={};stats=[];tab=[]
    for group,m in [('all',strict|~strict),('strict',strict),('white',strict&(answer==white)),('other',strict&(answer!=white))]:
        if not m.any():continue
        ratio=lambda a,b0:flow.prev.ratio(a[m],b0[m],fam[m])
        g=report[group]=dict(n=int(m.sum()),white_energy=ratio(R[:,white]**2*1.1,norm),
            gate=ratio(v['gate']*dz,en),up=ratio(v['up']*dz,en),rounding=ratio((dz-v['gate']-v['up'])*dz,en))
        for tag,corr in [('no',R*0),('unit',R)]+list(zip(['bias','mean','zWhite','zAll'],v['pred'].transpose(1,0,2),strict=True)):
            val=y[:,N]+corr
            ask=m&eligible;selected=(val==val.max(1,keepdims=True)).sum(1)==1
            high=selected&(val.argmax(1)==original)
            g[tag]=dict(recovery=ratio(norm-total(R-corr),norm),eligible=int(ask.sum()),changed=int((~high&ask).sum()),
                  restored=int((high&(est!=original)&ask).sum()),new=int((~high&(est==original)&ask).sum()),
                  ties=int((~selected&ask).sum()))
    field=np.load(D/'field.npz');sentence=np.load(D/'sentence.npz')
    ix=sentence['ix'];maps=dict(np.load(D/'aliases.npz'))
    stable=np.array([x['stable10'] for x in lines(sent.D) if x['mode']=='auto' and x['method']=='StepHZ'])
    names=read(lock.D/'names.json')
    for tag,sel in maps.items():
        for rule in ['origin','pilot','oracle']:
            a=field[tag+'_'+rule];b0=sentence[tag+'_'+rule]
            one=a[:,3].astype(bool);two=b0[:,3].astype(bool)
            joint=one[ix]&two
            if tag in ['supplied','auto'] and rule=='origin':
                need(joint.tolist()==[v['both_frames'] for v in lines(sent.D) if v['mode']==tag and v['method']=='StepHZ'],'anchor')
            for group,m in [('same',stable|~stable),('stable10',stable)]:
                pair=m.reshape(-1,2).all(1)
                stats.append(dict(method=tag,organ=rule,group=group,n=int(m.sum()),pairs=int(pair.sum()),
                    correct_map=int((sel[ix]==ix)[m].sum()),all_field=int(one.sum()),field=int(one[ix][m].sum()),second=int(two[m].sum()),
                    joint=int(joint[m].sum()),both=int((joint.reshape(-1,2).all(1)&pair).sum())))
            for i,j in enumerate(ix):
                tab.append(dict(method=tag,organ=rule,taxon=names[j],matched=names[sel[j]],stable=bool(stable[i]),both=bool(joint[i]),
                    field=a[j].tolist(),sentence=b0[i].tolist()))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
