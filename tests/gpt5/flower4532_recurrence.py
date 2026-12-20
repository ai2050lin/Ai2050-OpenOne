"""Local P4532 extension: does the strongest impostor recur across rotations?"""
import p4524_base
from flower4532_bounds import *
O32=R32/'recurrence'
BASE32='b525081e4099853dc98164c0671ad1ae346e0ff604531b28c9fbd1a1248fef7c'
def recur32(q,log):
    m=panel28(M32);V=panel28(V32);r=readcsv16(M31)
    ids,cols=sides31(m)['evaluation'];n=len(ids);rows=[];cases=[];pan={}
    sup=read(R32/'supplement.json')
    need(file_sha(R32/'supplement.json')==BASE32 and sup['stage']==check32(V32)and file_sha(R32/'audit.json')==PARENT32,'parents')
    docs=docs31();test=['align','native','mean','tokensOnly','spelling']
    for step,method in enumerate(test):
        a,b,c,ix=V[method+'_competition'];ix=ix.astype(int)
        other=m['ids'][ix];bad=np.maximum(b,c)>=a-1e-7
        within=np.array([[r[g]['genus']==r[h]['genus']and r[g]['family']==r[h]['family'] for g,h in zip(ids,rr)]for rr in other])
        need(not (other==ids[None,:]).any(),'negative')
        same=(other==other[0]).all(0);allbad=bad.all(0)
        sameName=(ix//2==ix[0]//2).all(0)
        need(np.all(~sameName|same),'nested')
        # Use the current panel as a retrospective reference for other panels.
        follow=(other[1:]==other[0])
        pan[method]=np.stack([ix,other,bad,within])
        rows.append(dict(method=method,n=n,firstToHistory=int(follow[0].sum()),firstToCommon=int(follow[1].sum()),
             repeated=int(same.sum()),repeatName=int(sameName.sum()),allConflict=int(allbad.sum()),
             repeatAndConflict=int((same&allbad).sum()),repeatGenusConflict=int((same&allbad&within[0]).sum()),
             repeatBackgroundConflict=int((same&allbad&(m['owner'][ix[0]]<0)).sum()),repeatSixConflict=int((same&allbad&m['six'][ids]).sum())))
        for j,i in enumerate(ids):
            item=dict(method=method,code=r[i]['code'],same=bool(same[j]),sameName=bool(sameName[j]),six=bool(m['six'][i]),allConflict=bool(allbad[j]))
            for k,label in enumerate(ROLE32):
                item[label+'Rival']=r[other[k,j]]['code'];item[label+'Name']=docs[ix[k,j]]['name']
                item[label+'Margin']=a[k,j]-max(b[k,j],c[k,j])
            cases.append(item)
        log(method,step+1,len(test))
    archive20(O32,**pan)
    return dict(parent=BASE32,limit='Exposed fixed panels. Retrieval of the strongest false positive for each known selector itself uses non-target labels. Repeated negatives can reflect shared references and 4000 fixed background prompts. No prospective or independent prediction.'),cases,rows
if __name__=='__main__':
    stage32(O32,recur32,'After '+BASE32+'. For each target, record the species giving the highest nontarget activation in each rotation. Match history and common to the current-fold rival by species, also compare exact name. Report conflicts (margin <=1e-7), same-genus and existing six-correct subgroups. Descriptive only.',[V32,M32],['p4532_transfer.py','flower4532_bounds.py'])
    rec=dict(parent=BASE32,stage=check32(O32),code=file_sha(Path(__file__)),receipt=None)
    path=R32/'recurrence.json';emit28(path,rec)
    print(parent.now(),file_sha(path),flush=True)
