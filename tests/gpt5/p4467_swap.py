"""Intervene only on B24 at the last natural prompt token; hold the recipient prefix fixed."""
import p4467_shared as sh,p4467_summary as sr
from p4467_shared import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f,nat,interval)
ROOT=BASE/'swap';PF=ROOT/'preflight.json';D=ROOT/'local'
ARMS=['base','att','mlp','writes','recalc','pre','all']
REF='ce787b75bed98276e8a727aff1caa35bb4856fc0812199c4913a7749d06765c9'
RULE=('Exploratory after viewing hs24 vs hs25 joint matching. Use all 56 main species. '
 'Pair by genus first, within genus hash-sort species then pair; leftover hash-sorted globally '
 'and paired; same order, frame, field and name type. Both directions all prompts, no color or '
 'baseline correctness in pairing. At last prompt position in B24, hold recipient prefix constant. '
 'Replace O write only with MLP fixed, MLP write only with O fixed, both writes fixed to donor, '
 'or O then naturally recompute MLP. Compare incoming residual from donor with recipient writes '
 'fixed, natural baseline and full hs25 donor. Allow normal propagation thereafter. Native '
 'batch 8 pad64 and head64. Check all clean endpoints, full base logits, donor MLP reconstruction '
 'and no prefix change. Save native hs25/33/40, z34/9998, step1 scores, no generation claim. '
 'Primary outcome: opposite-expression natural donor uniquely retrieved at hs25. Recomputed-O arm '
 'must exceed MLP-alone by .10, paired cluster bootstrap 95% lower >0 and retain >=.5 of '
 'baseline-subtracted full hs25 donor gain. Full hs25 control must reproduce exact donor matches. '
 'Also assess hs33. Second outcome: on ordered pairs BOTH strict correct full natural words and '
 'unique first colours, DIFFERENT labels, first colour switches to donor. Need >=20 unordered '
 'species pairs covered, >=50% full hs25 control adoption, >=.1 gain vs MLP-only with positive '
 'lower CI. Report all, matched genus, other, and both-correct same-color controls. '
 'Joint 11-colour and unit effects descriptive only. No restoration of full knowledge from local patch. '
 'No model edit and no registered results. GPU>=12GiB host>=9GiB free, 1800s 5GiB.')
def pair(rows):
    groups={}
    for i,x in enumerate(rows[::16]):
        groups.setdefault(x['genus'],[]).append(i)
    def order(ids):return sorted(ids,key=lambda i:digest([4467,'B24',rows[i*16]['symbol']]))
    pairs=[];remaining=[]
    for g in sorted(groups):
        v=order(groups[g]);pairs+=list(zip(v[::2],v[1::2]))
        if len(v)%2:remaining.append(v[-1])
    v=order(remaining);pairs+=list(zip(v[::2],v[1::2]))
    need(sorted(i for z in pairs for i in z)==list(range(56)),'partition')
    ids=np.zeros(896,int)
    for i,j in pairs:
        ids[i*16:i*16+16]=np.arange(j*16,j*16+16)
        ids[j*16:j*16+16]=np.arange(i*16,i*16+16)
    need(np.all(ids[ids]==np.arange(896)),'reversal')
    return ids
def design():
    return sh.design(__file__,[HERE/('p4467_'+x+'.py') for x in ['trace','switch','contrast','summary']],
        'P4467 B24 末位注意力写入和 MLP 对跨名物种识别及颜色首词的分离作用',
        '换入另一植物的 B24 注意力输出后，重新计算该块 MLP 能迁移物种身份和颜色。','原生写入交叉替换，接收者前缀固定，跟踪 B34 9998 和首词。',
        RULE,'swap',dict(parent=REF,arms=ARMS),True)
def prior():
    sh.prior();b.prior(sr)
    need(file_sha(sr.D/'index.json')==REF,'parent')
if __name__=='__main__':
    import p4467_switch as gpu,p4467_contrast as sc
    execute(src.arguments(),ROOT,design,gpu.run,sc.score,prior,True,5)
