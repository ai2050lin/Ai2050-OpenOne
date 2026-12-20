"""Original next-token behavior and grouped score concordance under fixed changes."""
import p4524_base
from p4527_mechanism import *
def obs27(m,q):
    z=np.load(m['d']/'scores.npy').reshape(-1,2,2,16)[m['idx']]
    return clr26(z[:,:,:,:11].astype(float)),winner15(z,q)
def behavior27(q,log):
    need(book(G27)['scopePass'],'scope');m=bundle27('fresh')
    z,w=obs27(m,q);y=m['y'];p=m['pairs'];i,j=p.T
    stable=(w==w[:,:1,:1]).all((1,2))&(w[:,0,0]>=0);correct=(w==y[:,None,None]).all((1,2))
    questions=read(D27/'questions.json')
    report={};rows=[];cases=[];arr={}
    need(len(set(tuple(v['ids'])for v in questions))==len(w)*4,'unique')
    for k,v in enumerate(m['a']):
        need(all(t['code']==v['code'] and t['gold']==y[k] and t['noun']==v[['taxon','alias'][r//2]] and
           seq24(t)==m['seq'][k][r//2]and t['order']==['NP','PN'][r%2] for r,t in enumerate(questions[4*k:4*k+4])),'ordered')
        cases.append(dict(code=v['code'],taxon=v['taxon'],alias=v['alias'],family=v['family'],genus=v['genus'],color=v['color'],
            moderate=v['moderate'],strong=v['strong'],cross=v['cross'],correct=correct[k],stable=stable[k],
            top='|'.join(inv.HUES[t]if t>=0 else 'other'for t in w[k].ravel())))
    for key in ('all','moderate','strong','cross','rare','newGenus'):
        s=np.unique(p[m['masks'][key]])
        if not len(s):continue
        report[key]=dict(n=len(s),stable=int(stable[s].sum()),correct=int(correct[s].sum()),top1=float((w[s]==y[s,None,None]).mean()))
    log('original next token',1,2)
    d=z[i]-z[j];same=(d[:,:,0]*d[:,:,1]).mean((1,2));cross=(d[:,0]*d[:,1,::-1]).mean((1,2))
    den=(d**2).mean((1,2,3))
    both=correct[i]&correct[j];stable2=stable[i]&stable[j]
    distinct=stable2&(w[i,0,0]!=w[j,0,0]);sameOut=stable2&~distinct
    for scope,mask in m['masks'].items():
        if not mask.any():continue
        agg,counts=draws26(m,p[mask])
        e,a,c=agg(np.stack([den,same,cross],1)[mask]).T
        row=dict(scope=scope,**counts,stable=int(stable2[mask].sum()),equalStable=int(sameOut[mask].sum()),
            differentStable=int(distinct[mask].sum()),reference8=int(both[mask].sum()),hitGenera=count27(m['a'],p[mask&both])['genera'])
        ci21(row,'same',a/e);ci21(row,'cross',c/e)
        rows.append(row)
    archive20(V27,pairs=p,stable=stable,correct=correct,top=w,den=den,same=same,cross=cross)
    log('reference bounds',2,2)
    return dict(counts=report,passKnowledge=False,limit='The new panel lacks even a single moderate different-color pair, so dual-strong behavior cannot pass regardless of scores. Same-reference and all-four outcomes are diagnostics. Unique top must be a color token.'),cases,rows
if __name__=='__main__':
    stage27(V27,behavior27,DESIGN27['sample'],[G27,N27],['p4527_capture.py','p4527_mechanism.py'])
