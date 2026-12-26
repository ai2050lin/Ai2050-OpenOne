from p4651_panel import *
import numpy as np
def status(tag):
    out={}
    for pre in ['plant','part']:
        plan=read(L/('qwen.json' if tag[0]=='q'else 'glm.json'))
        plan=plan[:64] if pre=='plant' else plan[64:]
        gold=np.array([o['gold']for o in plan]);new=np.array([o['target']for o in plan])
        y=np.load(L/tag/(pre+'scores.npz'))['scores'];names=np.load(L/tag/(pre+'steps.npz'))['names']
        wins=y.argmax(-1);baseline=wins[0]
        ok=(baseline[:,:3]==gold[:,None]).all(1)
        if pre=='plant':
            ok&=(baseline[:,4:]==gold[:,None]).all(1)
            pairs=int(ok.reshape(-1,2).all(1).sum())
            assert (baseline[:,4]==baseline[np.arange(64)^1,0]).all()
        else:pairs=None
        teach=baseline[:,0]==gold
        out[pre]={'start':dict(eligible=int(ok.sum()),pairs=pairs,teachGold=int(teach.sum()),alreadyTarget=(baseline==new[:,None]).sum(0).tolist())}
        for k,win in zip(names,wins):
            hit=win==new[:,None];change=win!=baseline
            damage=change[:,4]
            good=(hit[:,0]&teach)
            strict=ok&hit[:,:3].all(1)&(~change[:,3:(6 if pre=='plant'else 5)].any(1))
            out[pre][k]=dict(teachFromGold=int(good.sum()),newHit=int((change[:,0]&hit[:,0]).sum()),correctAndOtherChanged=int((good&damage).sum()),correctAndOtherToTarget=int((good&damage&hit[:,4]).sum()),aliasNewHit=int((change[:,2]&hit[:,2]).sum()),otherPartChanged=int(change[:,3].sum()),strict=int(strict.sum()),pairs=int(strict.reshape(-1,2).all(1).sum())if pre=='plant'else None)
        print(tag,pre,out[pre]['start'],out[pre]['joint'])
    write(L/(tag+'_eligibility.json'),out)
if __name__=='__main__':status(sys.argv[1])
