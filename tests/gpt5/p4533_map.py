"""Identity and isolation checks for double withholding."""
import p4524_base
from p4533_base import *
def build33(q,log):
    m=panel28(M32);docs=docs31();r=readcsv16(M31);u=idx32()
    ids=m['ids'];bg=np.r_[484:6932,7588:8208].reshape(-1,2,2).transpose(1,0,2)
    need(np.array_equal(ids[bg],np.broadcast_to(np.arange(164,1931)[None,:,None],bg.shape)),'species')
    need(len({d['name']for d in docs})==4104 and all(docs[t]['name']==docs[t+1]['name']for t in range(0,8208,2)),'names')
    need(all(docs[x]['name']==r[ids[x]]['taxon']for x in bg[0,:,0]),'views')
    need(np.array_equal(ids[u],np.broadcast_to(np.arange(164)[None,:,None],u.shape)),'owner')
    fam=np.array([v['family'] for v in r]);gen=np.array([v['family']+'|'+v['genus']for v in r])
    names=np.array([d['name'].lower()for d in docs])
    out=dict(u=u,bg=bg,ids=ids,origin=sites31()['origin'],gen=gen);cases=[];rows=[]
    for h,side in enumerate(SIDES33):
        a,c=sides31(m)[side];b=np.unique(ids[c][ids[c]>=164])
        need(len(b)==[767,1000][h]and len(a)==[89,75][h],'sizes')
        out[side+'Targets']=a;out[side+'Rivals']=b
        same=gen[a,None]==gen[b]
        for i,g in enumerate(a):
            cases.append(dict(side=side,code=r[g]['code'],family=fam[g],genus=r[g]['genus'],rivals=len(b),
                 congeneric=int(same[i].sum()),six=bool(m['six'][g])))
        for k in range(3):
            for v in range(2):
                left=u[np.arange(3)!=k][:,a].ravel();right=bg[v,b-164].ravel()
                known=np.r_[left,right];test=np.r_[u[k,a].ravel(),bg[1-v,b-164].ravel()]
                need(not np.intersect1d(known,test).size and not set(docs[j]['name']for j in known)&set(docs[j]['name']for j in test),'leak')
                rows.append(dict(side=side,k=k,v=v,targets=len(a),rivals=len(b),visible=len(known),withheld=len(test),
                     families=len(set(fam[a])),rivalFamilies=len(set(fam[b])),congeneric=int((same.sum(1)>0).sum()),
                     multiple=int((same.sum(1)>1).sum()),caseFoldShared=len(set(names[known])&set(names[test])),
                     supportHash=digest(known.tolist()),heldHash=digest(test.tolist())))
        log(side,h+1,2)
    need(not set(fam[m['train']])&set(fam[~m['train']]),'families')
    archive20(M33,**out)
    return dict(names=len(set(names)),material=file_sha(M31/'local/questions.json'),limit='Each target supplies only 2 primary supports, each competitor only 1 visible name. 78 secondary histories excluded. Background coverage 2 names each.'),cases,rows
if __name__=='__main__':stage33(M33,build33,'Check family separation, roles, background identities and exact overlap before fitting.')
