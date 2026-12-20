"""Whole-name rotations and material checks. All support IDs outside query set per fold."""
import p4524_base
from p4532_base import *
def roster32(q,log):
    m=sites31();d=docs31();r,p=samples29();u=idx32()
    ids=m['ids'];owner=m['owner'];cuts=offsets31(d)
    tokens=np.concatenate([row['ids'][row['start']:row['pos'][0]+1]for row in d])
    need(len(tokens)==47980 and len(set(row['text']for row in d))==len(d)==8208,'inputs')
    strings=np.array([row['name']for row in d])
    need(np.array_equal(strings[::2],strings[1::2]) and len(set(strings[::2]))==4104,'names')
    need(np.array_equal(owner[u],np.broadcast_to(np.arange(164)[None,:,None],u.shape)),'owner')
    rows=[];cases=[];groups=readcsv16(M31)
    log('inputs',1,3)
    for i in range(164):
        for k,label in enumerate(ROLE32):
            j=u[k,i,0];v=r[i];s=strings[j];other=u[np.arange(3)!=k,i,0]
            seq=lambda z:tokens[cuts[z]:cuts[z+1]]
            need(s==v[['taxon','historical','common'][k]] and np.array_equal(seq(j),seq(j+1)),'identity')
            a=set(seq(j));b=set(np.concatenate([seq(x)for x in other]))
            cases.append(dict(code=v['code'],target=i,side='dev'if m['train'][i]else 'eval',family=v['family'],genus=v['genus'],
                 color=v['color'],six=bool(m['six'][i]),prior=int(m['group'][i]),role=label,name=s,NP=int(j),PN=int(j+1),
                 support1=int(other[0]),support2=int(other[1]),length=len(seq(j)),shared=len(a&b),noToken=not bool(a&b),
                 anyLastWord=any(s.split()[-1].lower()==strings[t].split()[-1].lower()for t in other),epithet=v['epithet']))
    for pool,(kid,col)in sides31(m).items():
        for k,role in enumerate(ROLE32):
            z=fold32(m,kid,col,k)
            anchors=u[np.arange(3)!=k][:,kid].ravel()
            need(not set(strings[z])&set(strings[anchors]),'matched')
            rows.append(dict(pool=pool,role=role,targets=len(kid),families=len(set(groups[i]['family']for i in kid)),
                 nprompts=len(z),nSupport=len(anchors),positive=int((owner[z]>=0).sum()),negOutside=int((owner[z]<0).sum()),
                 six=int(m['six'][kid].sum()),noToken=sum(c['noToken']for c in cases if c['target']in kid and c['role']==role)))
    log('roles',2,3)
    sides=sides31(m);left=sides['development'][1];right=sides['evaluation'][1]
    need(not {groups[i]['family']for i in ids[left]}&{groups[i]['family']for i in ids[right]},'family')
    need(np.array_equal(np.unique(np.concatenate([fold32(m,*sides['full'],k) for k in range(3)])),np.arange(8208)),'coverage')
    archive20(M32,indices=u,tokens=tokens,offsets=cuts,train=m['train'],owner=owner,ids=ids,six=m['six'],group=m['group'])
    log('checks',3,3)
    return dict(names=4104,anchorNames=492,additional=78,distinctTokens=len(set(tokens)),questionHash=digest(d),
       limit='164 subjects, three primary names each, not independent. Controls self-match only in rotation. Use no identity oracle to select a response.'),cases,rows
if __name__=='__main__':stage32(M32,roster32,SPEC32['design'])
