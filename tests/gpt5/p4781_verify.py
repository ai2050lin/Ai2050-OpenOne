"""Independent CPU reduction from saved cases by subset size, not ordered paths."""
from p4781_audit import *
from math import comb
def main():
    with (R/'case_results.jsonl').open(encoding='utf8')as f:cases=[json.loads(s) for s in f]
    assert len(cases)==N
    con=read(R/'conclusion.json');result={}
    for st in styles:
        r=con['groups'][st]['all']
        i=np.array([q['row']for q in cases if q['valid']and q['style']==st])
        opt=np.stack([cases[k]['options']for k in i])
        y=np.stack([cases[k]['top3']for k in i])[:,:,0]
        correct=y==tokens[idx[i],None]
        k=np.arange(len(i));m=opt[k,:,idx[i]]-opt[k,:,idx[i]^1]
        delta(m,np.array([cases[t]['m']for t in i]),1e-7)
        assert correct.sum(0).tolist()==[r['metrics'][q]['ok']for q in arms]
        U=np.stack([cases[t]['up']for t in i]);p=rank['H'][i]
        D=U[p==1].mean(0)-U[p==0].mean(0)
        delta(D,np.array([r['metrics'][q]['up'][0]for q in arms]),1e-7)
        vals=[sum((D[2+b]-D[2+b+(1<<s)])/(8*comb(3,b.bit_count())) for b in range(16)if not(b&(1<<s))) for s in range(4)]
        delta(np.array(vals),np.array([r['shap']['up'][key]['amount'][0]for key in 'QKVC']),1e-7)
        u=m.mean(0)
        v=u[j('off')]-u[j('cutboth')]-u[0]+u[j('dropboth')]
        delta(np.array([v]),r['joint']['both']['interaction'][0],1e-7)
        z={};g={}
        for k in ['clean','off','fix','rescue8','lockboth','cutboth','wrong','h15','rotH','rotOff','peer','opposite']:
            z[k]=[int((correct[:,j(k)]&(p==x)).sum()) for x in [0,1]]
            g[k]=int(((correct[:,j(k)])&(~correct[:,j('off')])&correct[:,0]).sum())
        result[st]=dict(up=vals,interaction=v,byRank=z,rescuedOriginallyRight=g,
           sameTop=int((y[:,0]==y[:,j('rescue8')]).sum()),n=len(i),useFirst=int((y[:,0]==tokens[idx[i]^p]).sum()))
        assert result[st]['useFirst']==r['first']
    write(R/'verify.json',result);print(run,'readback passed',len(cases)*len(arms))
if __name__=='__main__':main()
