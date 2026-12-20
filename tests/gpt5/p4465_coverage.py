"""Post-outcome, RU only. How many protected objects must be inspected? No retuning of primary gates."""
import traceback,math
import p4465_predict as p,p4465_trial as t,p4465_outcome as out,p4465_rank as h
from p4465_predict import (BASE,m,a,Path,src,host,parent,file_sha,digest,np,need,read,save,SCALES,validate_plan,check_write,HERE,HUES)
ROOT=BASE/'coverage'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='3bde514dcae602547827c13f22eb15c84347aaa4b023364a78f80416336c7a00'
RULE=('Post hoc operational budget audit only. Retain original 10 percent gate failures. Use unchanged '
 'P4465 rankings. Report list sizes to cover 80% and all observed harms, tie-robust upper ends and '
 'precision at 10/20/30%. Count predicted flips plus a single BF16 spacing around top for fixed buffer. '
 'Main, all unambiguous colour firsts irrespective of reference, P4464 8/8 known fields and stable 16/16. '
 'Check both names and other fields as a joint consistent same-new-colour requirement, with no other '
 'strict loss anywhere, per actual whole-column dose. Not an editing trial; no learned or new threshold '
 'treated as confirmed. No GPU. Old calibration only. CPU 180s, disk 128MiB.')
def design():
    need(file_sha(BASE/'verification.json')==REF,'parent')
    q=p.c.prior()
    split=p.cohort(q)
    plan=m.base_plan(__file__,[Path(t.__file__),Path(p.__file__),Path(h.__file__),Path(out.__file__)],
      'P4465 复算受损对象覆盖预算、资料无关的首选保护与同物双名称风险',
      '区分名单硬上限和风险排序误差。','用同一分数排序，仅增加到 20% 物种就能覆盖所有小剂量受损物种。',
      '保留原失败，按固定排序算命中所需预算和同分上下限。','样本选择、颜色多解、低精度并列。',RULE,
      'p4465-coverage',2048,q,split,dict(layers=[34,40],readouts=['answer'],targets=['B34/U9998'],
        boundary='Saved forecasts and actual scores only, no model replay.'),dict(audit=REF))
    plan['acquisition']['inputs_sha256']=digest([x['ids'] for x in q['cases']])
    validate_plan(plan)
    return plan,q,split
def ordering(scope,scores,damages,level):
    if level=='species':
        active=scope.reshape(-1,16).any(1)
        scores=np.where(scope,scores,-np.inf).reshape(-1,16).max(1)
        damages=(scope&damages).reshape(-1,16).any(1)
    else:active=scope
    order=np.array(sorted(np.flatnonzero(active),key=lambda i:(-float(scores[i]),digest([4465,int(i)]))))
    n=len(order)
    targets=np.flatnonzero(damages[order])
    hits=len(targets)
    z=dict(n=n,hits=hits)
    for k in [10,20,30]:
        b=math.ceil(k*n/100)
        z['budget'+str(k)]=b
        z['hit'+str(k)]=int((targets<b).sum())
    for k in [80,100]:
        pos=int(targets[math.ceil(k*hits/100)-1])+1 if hits else 0
        z['cost'+str(k)]=pos
        z['inclusive'+str(k)]=int((scores[order]>=scores[order[pos-1]]).sum()) if hits else 0
    return z,order
def compute(q,s):
    y=out.load(t.D/'observed.npz')
    pred=out.load(p.D/'prediction.npz')
    prior=read(p.D/'risk.json')
    first=h.unpack(y['base'],q)[0]
    main=np.arange(2048)>=256
    eligible=h.baseline(q)&main
    stable_field=np.broadcast_to(eligible.reshape(128,8,2).all(1)[:,None,:],(128,8,2)).ravel()
    stable=np.repeat(eligible.reshape(128,16).all(1),16)
    masks=dict(strict=eligible,colour=main&(first>=0),field=stable_field,all16=stable,held=eligible&np.isin(np.arange(2048),s['held']))
    table=[];summary=[];edits=[]
    need(stable_field.sum()==376 and stable.sum()==112,'known')
    for key in SCALES:
        actual=h.unpack(y[key],q)[0]
        damage=actual!=first
        arr=actual.reshape(128,8,2)
        supported=stable_field.reshape(128,8,2)[:,0]
        consistent=(arr==arr[:,0:1,:]).all(1)&(arr[:,0]>=0)&(arr[:,0]!=first.reshape(128,8,2)[:,0])&supported
        for i,j in np.argwhere(supported):
            hit=bool(consistent[i,j])
            group=np.arange(2048)//16==i
            part=np.arange(2048)%2==j
            other=eligible&damage&~(group&part)
            edits.append(dict(arm=key,symbol=q['cases'][int(i)*16]['symbol'],field=['flower','fruitseed'][j],
               correct_initial=HUES[first[16*i+j]],losses=int((group&part&damage).sum()),both_names_new=hit,
               same_species_other=int((group&other).sum()),other_species=int((other&~group).sum()),
               protected=hit and not other.any()))
        for meth in ['base','direct','last','full','scalar','flat']:
            label='base' if meth=='base' else key+'_'+meth
            data=pred[label]
            values=h.risk(data,first,q)
            flagged=values>=0
            step=np.exp2(np.floor(np.log2(np.maximum(np.abs(data[:,2].astype(float)),1e-30)))-7)
            extra=values>=-step
            for group,scope in masks.items():
                for level in ['rows','species']:
                    info,order=ordering(scope,values,damage,level)
                    if group=='strict':
                        need(order[:info['budget10']].tolist()==prior[label]['main'][level],'precomputed budget')
                    row=dict(arm=key,method=meth,panel=group,level=level,**info)
                    for mode,flag in [('zero',flagged),('one',extra)]:
                        ot=flag&scope;dam=damage&scope
                        if level=='species':
                            ot=ot.reshape(128,16).any(1);dam=dam.reshape(128,16).any(1)
                        row[mode+'_flag']=int(ot.sum());row[mode+'_hit']=int((ot&dam).sum())
                    summary.append(row)
            if meth!='full':continue
            _,seq=ordering(eligible,values,damage,'species')
            for seqno,i in enumerate(seq,1):
                k=16*int(i)
                take=slice(k,k+16)
                best=int(np.where(eligible[take],values[take],-np.inf).argmax())+k
                x=q['cases'][best]
                table.append(dict(case_id=key+'_'+x['symbol'],arm=key,rank=seqno,symbol=x['symbol'],sentinel=x['case_id'],
                     score=float(values[best]),eligible=int(eligible[take].sum()),losses=int((eligible&damage)[take].sum()),
                     changed_to_tie=int((eligible&damage&(y[key][:,2]==y[key][:,3]))[take].sum())))
    src.write_csv(D/'facts.csv',edits)
    main=[v for v in summary if v['panel']=='strict' and v['level']=='species' and v['method']=='full']
    return dict(covered20=all(v['hit20']==v['hits'] for v in main[:2]),species=main,
            consistent=sum(v['both_names_new'] for v in edits),protected=sum(v['protected'] for v in edits)),table,summary
def main(args):
    check_write(ROOT,2**27)
    plan,q,s=design()
    if args.action=='check':return host.preflight(plan,ROOT,args.token_file)
    host.reviewed(plan,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    for x in (p,t):
        need(src.inventory(x.D)==read(x.D/'index.json')['files'] and
            read(BASE/'verification.json')['runs'][x.__name__]['index']==file_sha(x.D/'index.json'),'parent')
    if args.action=='local':
        D.mkdir();idx=dict(state='failed',start=parent.now(),run_id=None)
        try:
            host.write(D,*compute(q,s),first=True)
            need(plan==design()[0],'drift')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    need(read(D/'index.json')['files']==src.inventory(D),'identity')
    host.write(D,*compute(q,s),first=False)
    print('verified',file_sha(D/'index.json'))
if __name__=='__main__':main(src.arguments())
