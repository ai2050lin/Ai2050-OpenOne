"""Set-valued upper bounds for ungenerated branches, and exact closed-hue invariance for generated ties."""
import p4524_base
from p4535_ties import *
B35=R35/'bounds'
RULE35='Never reinterpret a prefix as success. Upper bound for any first-max tie choice: full canonical single word under P4464 lower/strip/gray. A first maximal token must be a prefix of the registered label; grant arbitrary continuation even when the model might never produce it. All-uppercase/lowercase equivalent. Accept any partial white space prefix; treat all literal ASCII prefixes, boundary tokens conservatively. Separately check development word invariance when ALL tied continuations close the same label. No alternative branch inference, no change to thresholds.'
def limit35(q,log):
    d=Z35/'local';w=G35/'local';idx=read(d/'items.json')
    opts={tuple(k):v for k,v in zip(idx,read(d/'maxima.json'))}
    m=panel28(M34);s=panel28(E34)['obs'].reshape(-1,16);raw=s[:,11].astype(int)
    y=m['gold'];r=readcsv16(M31);labels=np.repeat(y,4)
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    pal=dict(zip(inv.HUES,range(11)));pal['grey']=pal['gray']
    form=lambda t:tok.decode([t],skip_special_tokens=False)
    def support(t):
        text=form(t)
        if not text.isascii():return set(pal.values())
        pre=re.split(r'["”\r\n]|<\|',text,maxsplit=1)[0].strip().lower()
        return {z for hue,z in pal.items()if hue.startswith(pre)}
    ties=s[:,13]==s[:,14]
    need({j for h,j in idx if h==0}==set(np.where(ties)[0]),'all first ties')
    allfirst=[opts.get((0,j),[int(t)])for j,t in enumerate(raw)]
    top=np.array([labels[j]in support(int(t))for j,t in enumerate(raw)])
    any0=np.array([any(labels[j]in support(t)for t in ts)for j,ts in enumerate(allfirst)])
    unique=top&~ties;normal=winner15(s,q)==labels
    need(np.all(~normal|unique)and np.all(~unique|top)and np.all(~top|any0),'bounds')
    seq=read(w/'tokens.json');dev=np.flatnonzero(m['dev']);clean=np.zeros(len(raw),bool);invariant=clean.copy()
    errors=Counter();cases=[]
    for j,T in enumerate(seq):
        u=int(dev[j//4]*4+j%4);term=word(T,tok)[2];clean[u]=term==labels[u]
        ok=term>=0;firstTie=False
        for h,t in enumerate(T):
            choices=opts.get((h,u if h==0 else j),[t])
            if len(choices)<2:continue
            need(t in choices,'winner')
            # At h>0, all tied tokens must close, with the same recognized word incl chosen branch.
            same=all(word(T[:h]+[a],tok)[2]==term and term>=0 for a in choices)
            ok&=same
            if h==0:firstTie=True
            key='first'if not h else 'endSame'if same else 'endOther'
            errors[key]+=1
            cases.append(dict(code=r[dev[j//4]]['code'],question=j,step=h,chosen=form(t),choices=json.dumps([form(k)for k in choices]),sameComplete=same,firstTied=firstTie,word=term))
        invariant[u]=clean[u]and ok
        need(not clean[u] or top[u],'valid bound')
    log('labels',1,2);rows=[];out={}
    for scope in ['dev','devClean','primary','strong','all','same','strict']:
        pair=m['pair'][m['scope_'+scope]];i,j=pair.T
        sub=np.unique(pair)
        for k,a in [('original',normal),('uniquePrefix',unique),('greedyPrefix',top),('anyMaxPrefix',any0),('closed',clean),('tieSafe',invariant)]:
            if not scope.startswith('dev')and k in ['closed','tieSafe']:continue
            yes=a.reshape(len(r),4);good=yes.all(1);both=good[i]&good[j]
            rows.append(dict(scope=scope,method=k,species=len(sub),questions=int(yes[sub].sum()),four=int(good[sub].sum()),
                pairs=len(i),both=int(both.sum()),genera=len(set(m['gen'][i[both]])),families=len(set(m['family'][i[both]]))))
            if scope=='primary'and k=='anyMaxPrefix':out['possible']=[[r[t]['code']for t in q0]for q0 in pair[both]]
    out.update(counts=dict(errors),devFour=int(invariant.reshape(-1,4)[dev].all(1).sum()),devAnswers=int(invariant.sum()),
        allFirstTied=int(ties.sum()),devFirstTied=int(ties.reshape(-1,4)[dev].sum()),
        nonAscii=sum(any(not form(t).isascii() for t in ts)for ts in allfirst),limit=RULE35)
    archive20(B35,normal=normal,unique=unique,top=top,any0=any0,invariant=invariant,clean=clean)
    log('bound',2,2);return out,cases,rows
if __name__=='__main__':stage35(B35,limit35,RULE35,[G35,C35,Z35],['p4535_words.py','p4535_ties.py','p4464_score.py'])
