"""P4478 local readback. Verify data, all vocabulary winners, primal/dual witnesses and held-view spill by taxon."""
import csv,re
from tokenizers import Tokenizer
import p4473_verify as audit, p4478_frontier as final
import p4478_threshold as th, p4478_sentence as sent
import p4478_control as ctl
from p4478_frontier import (tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,mat,nat)
def material(q,stage=fresh):
    rows=q['cases'];old=read(n.D/'questions.json')['cases']+read(nat.D/'questions.json')['cases']
    extra=[v for v in rows if v['set']=='guards']
    pool={v['taxon']:v for v in read(nat.m.D/'pool.json')}
    names={x['taxon'] for x in rows}
    if stage==sent:old=old+read(fresh.D/'questions.json')['cases']
    refs={k:pool[k] for k in names}
    token=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    need(not {v['text'] for v in rows}&{v['text'] for v in old},'exposure')
    for fn in [lambda u:u['taxon'].split()[1][:5],lambda u:u['genus'],lambda u:u['noun'].lower()]:
        need(not {fn(v) for v in extra}&{fn(v) for v in old},'guard')
    def syn(group):return {s for w in group for s in pool[w['taxon']]['syn']}
    need(syn(old).isdisjoint(syn(extra)),'aliases')
    for v in rows:
        a=refs[v['taxon']];f=v['field'];s=v['text']
        need(a['new'] and not a['seen'] and a[v['name']]==v['noun'] and a[f+'_sources']==v['sources'],'lineage')
        need((HUES[v['gold']] if v['gold'] is not None else '')==a[f],'gold')
        ids=token.encode(s,add_special_tokens=False).ids
        need(v['ids']==ids and v['pos'][-1]==len(ids)-1 and max(v['spans']['N']+v['spans']['P'])<v['pos'][-1],'tokens')
        for k,value in [('P',f),('N',v['noun'])]:need(token.decode([ids[i] for i in v['spans'][k]]).strip()==value,'span')
        need(not (set(HUES)&set(re.findall('[a-z]+',s.lower()))),'no answer')
    inv=nat.m
    for tag,path in [('USDA',mat.USDA),('KO',inv.p.F),('NHM',inv.nh.F)]:
        ref={v['usda'] if tag=='USDA' else v['raw'][tag][0]:v for v in refs.values() if tag=='USDA' or tag in v['raw']}
        with path.open(encoding='cp1252' if tag=='USDA' else 'utf-8-sig',errors='replace',newline='') as f:
            for i,x in enumerate(csv.DictReader(f),2):
                if i not in ref:continue
                v=ref.pop(i)
                if tag=='USDA':need(x['Common Name']==v['common'] and x['Symbol']==v['code'] and
                    x['Scientific Name with Author'].split()[:2]==v['taxon'].split() and not x['Synonym Symbol'],'usda')
                elif tag=='KO':need(x['standard_taxon_name_binominal'].strip()==v['taxon'] and v['raw'][tag][1:]==[x[k] for k in
                    ['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']],'ko')
                else:need(x['taxon'].strip()==v['taxon'] and v['raw'][tag][1:]==[x['wfo'],x['flower colour'],x['fruit colour']],'nhm')
        need(not ref,'source lines')
    return dict(n=len(rows),species=len(names),unseen_guards=len({v['taxon'] for v in extra}))
def decisions(q,mod=fresh):
    token=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seen=[];tot=0;maxerr=0;rel=[]
    for stage in ['pilot','main']:
        raw=np.load(mod.D/f'{stage}_logits.npy',mmap_mode='r')
        base=np.load(mod.D/f'{stage}_base.npz')['scores']
        xs=[v for v in q['cases'] if v['stage']==stage]
        saved=lines(mod.D) if mod==fresh else read(mod.D/'natural.json')
        tab=[v for v in saved if v['stage']==stage]
        decisions=audit.decisions(base[:,None],q)[:,0]
        seq=read(mod.D/f'{stage}_words.json')['tokens']
        for k in range(0,len(raw),24):
            ix=slice(k,k+24);logit=audit.bits(raw[ix])
            need(np.array_equal(np.partition(logit,-2,1)[:,-2:][:,::-1],base[ix,13:15]),'winners')
            need(np.array_equal(np.take_along_axis(logit,base[ix,11:13].astype(int),axis=1),base[ix,13:15]),'ids')
            for j,w in enumerate(q['design']['choices']):
                score=np.logaddexp.reduce(logit[:,w].astype(float),axis=1)
                maxerr=max(maxerr,float(abs(score-base[ix,j]).max()))
        tot+=raw.size
        for v,row,d,t in zip(xs,tab,decisions,seq,strict=True):
            text=token.decode(t,skip_special_tokens=False)
            word=re.split('["”\r\n]|<\\|',text,maxsplit=1)[0].lower().strip().replace('grey','gray')
            stop=any(vv in text for vv in '"”\r\n') or t[-1] in [151643,151645]
            value=None if v['gold'] is None else bool(stop and d==v['gold'] and word==HUES[d])
            need(v['case_id']==row['id'] and text==row['actual'] and row['first']==d and value==row['strict'],'words')
            seen.append(value)
        a=np.load(mod.D/f'{stage}_address.npz')
        for key in ['gate','up']:
            delta=f64(a['x'])@f64(a[key+'_row'])-f64(a[key])
            rel.append(float(np.linalg.norm(delta)/np.linalg.norm(f64(a[key]))))
    need(maxerr<1e-5 and max(rel)<.01,'natural precision')
    return dict(scores=tot,maxerr=maxerr,relative=rel,unknown=seen.count(None))
def witnesses(q):
    Q=read(fresh.D/'questions.json');s=read(fit.D/'anchors.json')
    subjects=np.array(s['latin']);common=np.array(s['common'])
    choose=np.load(n.D/'retrieval.npz')['hs32WD'].sum(0).argmax(1)
    need(np.array_equal(choose,s['pick']),'auto')
    def readx(d):
        z=np.load(d/'main_address.npz')
        h=audit.bits(z['x']).astype(float)
        g=audit.bits(z['gate']).astype(float)[:,None]
        return (h*g)/(1+np.exp(-g))
    A=readx(n.D);C=readx(fresh.D)
    train=np.array([u['noun'] for u in p.data()['cases']])
    ids=np.r_[subjects,subjects]
    alias=np.r_[common,common[choose]]
    targets=(train[None,:]==ids[:,None])|(train[None,:]==alias[:,None])
    need(np.array_equal(targets,np.load(fit.D/'targets.npy').T),'target names')
    dual=np.load(fit.D/'dual.npz')['w']
    w=np.load(fit.D/'Minimax.npy');B=np.load(fit.D/'Match.npy')
    mag=lambda x:np.linalg.norm(x,axis=1)
    ans=w@A.T
    lam=mag(dual@A)
    den=(abs(dual)*(~targets)).sum(1)
    lo=((dual*targets).sum(1)-mag(w)*lam)/den
    hi=(abs(ans)*(~targets)).max(1)
    diff=float(abs(lo-hi).max())
    need(diff<2e-6 and abs(ans[targets]-1).max()<2e-6 and abs(mag(w)-mag(B)).max()<1e-6,'fit')
    subject=np.array([v['taxon'] for v in Q['cases'] if v['stage']=='main'])
    field=np.array([v['field'] for v in Q['cases'] if v['stage']=='main'])
    own=(subjects[:,None]==subject[None,:])&(field=='flower')
    need((own.sum(1)==4).all(),'fresh membership')
    X=np.vstack([A,C]);goal=targets[:340]
    Z=np.load(final.D/'solution.npz');L=Z['dual'];U=Z['primal']
    result=U@X.T;new=result[:,len(A):];old=result[:,:len(A)]
    err=max(float(np.max(abs(old[goal]-1))),float(.5-new[own].min()),float(abs(new[~own]).max()-.1),float(abs(old[~goal]).max()-.1))
    dl=L[:,:len(A)];dh=L[:,len(A):]
    need((dh[own]>=0).all(),'dual sign')
    lower=((dl*goal).sum(1)+.5*(dh*own).sum(1)-.1*((abs(dl)*~goal).sum(1)+(abs(dh)*~own).sum(1)))/mag(dl@A+dh@C)
    gap=float(np.max(abs((mag(U)-lower)/mag(U))))
    need(err<2.e-6 and (gap<1.e-5 or not Z['ok'].all()),'all witnesses')
    return dict(fit_error=diff,oracle_error=err,gap=gap,entries=int(ans.size+result.size))
def transfers(q):
    rows=[v for v in q['cases'] if v['stage']=='main']
    targets=read(lock.D/'names.json')
    new=np.array([v['taxon'] for v in rows])
    field=np.array([v['field'] for v in rows]);ref=lines(tr.D)
    scope={(v['method'],v['mode'],v['taxon']):v for v in ref if not v['cal']}
    comp=0;err=0
    for tag,l in [('Z',34),('L28',28),('L30',30),('Minimax',34),('Match',34),('Target',34)]:
        if l==34:
            raw=np.load(fresh.D/'main_address.npz')
            gate=audit.bits(raw['gate']).astype(float)[:,None]
            x=audit.bits(raw['x']).astype(float)*(gate/(1+np.exp(-gate)))
        else:x=audit.bits(np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')[:,3]).astype(float)
        y=np.load(fit.D/(tag+'.npy'));exp=np.load(tr.D/(tag+'.npz'))['scores']
        for i in range(0,len(rows),384):
            z=x[i:i+384]@y.T
            err=max(err,float(abs(z-exp[:,i:i+384].T).max()))
        comp+=exp.size
    need(err<1.e-8,'native')
    part=np.load(tr.D/'part.npy')
    a=np.load(tr.D/'L28.npz')['scores'];z=np.load(tr.D/'Z.npz')['scores']
    checked=0;in_pool=np.isin(new,targets)
    for key,y in [('Z',z),('L28',a),('PProd',a*z*part),('PL282',a*a*part),('PZ2',z*z*part),
                  ('Minimax',np.load(tr.D/'Minimax.npz')['scores']),('Match',np.load(tr.D/'Match.npz')['scores'])]:
        for i,v in enumerate(y):
            name=targets[i%340]
            mask=(new==name)&(field=='flower');wrong=(new!=name)&(field=='flower')&in_pool
            row=scope[key,'auto' if i>=340 else 'supplied',name]
            need(abs(v[mask].min()-row['own'])<1.e-10 and abs(abs(v[wrong]).max()-row['spill'])<1.e-10,'max')
            need(bool(v[mask].min()>=.50 and abs(v[~mask]).max()<=.1)==row['full'],'full')
            checked+=1
    return dict(comparisons=comp,maxerr=err,checks=checked)
def classify():
    names=read(lock.D/'names.json')
    known=lines(n.D)+[v for v in lines(fresh.D) if v['group']=='main' and v['field']=='flower']
    answers={}
    for v in known:
        if v['stage']=='main':answers.setdefault(v['name'],[]).append(v['strict'])
    aliases=read(fit.D/'anchors.json')['common']
    values={}
    for mod,stage in [(fresh,th),(sent,sent)]:
        rows=[v for v in read(mod.D/'questions.json')['cases'] if v['stage']=='main']
        taxon=np.array([v['taxon'] for v in rows]);flower=np.array([v['field']=='flower' for v in rows])
        tmp=np.load(mod.D/'main_address.npz')
        g=audit.bits(tmp['gate']).astype(float)
        X=(audit.bits(tmp['x']).astype(float)*g[:,None])/(1+np.exp(-g[:,None]))
        H=audit.bits(np.load(mod.D/'main_hs30.npy',mmap_mode='r')[:,-1]).astype(float)
        A=audit.bits(np.load(mod.D/'main_hs28.npy',mmap_mode='r')[:,-1]).astype(float)
        side=np.load(lock.D/'part.npz')
        P=A@side['w']>=side['offset']+.5
        Y=P[:,None]&(H@np.load(fit.D/'L30.npy').T>=.5)&(X@np.load(fit.D/'Z.npy').T>=.5)
        checked=0
        for u in lines(stage.D):
            if u['method']!='StepHZ':continue
            i=names.index(u['taxon']);j=i+340*(u['mode']=='auto')
            own=(taxon==names[i])&flower
            ok=bool(np.array_equal(Y[:,j],own))
            need(ok==u['full'],'rule')
            all8=answers[names[i]]+answers[aliases[i]]
            need(len(all8)==8 and all(all8)==u['stable8'],'stable')
            if mod==fresh:values[j]=ok
            else:need((ok and values[j])==u['both_frames'],'joint')
            checked+=1
        need(checked==(680 if mod==fresh else 340),'subjects')
    return dict(checked=1020)
@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20);stats={};last=''
    for mod in [fit,lock,fresh,tr,final,th,sent,ctl]:
        v=audit.stage(mod);stats[mod.ROOT.name]=v
        need(v['start']>last,'sequence');last=v['end']
        _,q,s=mod.design()
        result,tab,summary=mod.score(q,s,False)
        need(result==read(mod.D/'conclusion.json') and tab==lines(mod.D),'report')
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    q=fresh.data()
    report=dict(local_only=True,previous=fit.REF,stages=stats,code=file_sha(HERE/'p4478_verify.py'),
        bytes=sum(x['bytes'] for x in stats.values()),sources=material(q),decisions=decisions(q),proof=witnesses(q),transfer=transfers(q))
    report.update(sentence_sources=material(sent.data(),sent),sentence_decisions=decisions(sent.data(),sent),classify=classify())
    anchors=read(fit.D/'anchors.json')
    names=np.array(anchors['latin']+anchors['common'])
    Y=np.array([v['noun'] for v in p.data()['cases']])[:,None]==names
    report['control']={}
    for k in ['H','X','Z']:
        data=ctl.state(n.D,k)
        delta=abs(data@np.load(ctl.D/f'{k}.npy').T-Y)
        need(delta.max()<1e-7,'ungated')
        report['control'][k]=float(delta.max())
    path=BASE/'verification.json'
    if not path.exists():save(path,report)
    need(report==read(path),'verification')
    print('verified',file_sha(path))
if __name__=='__main__':main()
