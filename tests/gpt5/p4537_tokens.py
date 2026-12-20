"""Recover ALL possible target words for each prompt from first-step maxima, keeping the original scoring too."""
import p4524_base
from p4537_base import *
def tokens37(q,log):
    m=panel28(M34);y=m['gold'];mdev=m['dev'];e=panel28(E34);z=e['obs'].reshape(-1,16)
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    names=list(inv.HUES);r=readcsv16(M31)
    ties={a:v for (h,a),v in zip(read(Z35/'local/items.json'),read(Z35/'local/maxima.json'))if not h}
    need(set(ties)==set(np.flatnonzero(z[:,13]==z[:,14])),'ties')
    ids=[ties.get(i,[int(v)])for i,v in enumerate(z[:,11])]
    strings={k:tok.decode([k],skip_special_tokens=False).strip().lower()for row in ids for k in row}
    def match(s):
        need(s.isascii()and s.isalpha(),'prefix')
        return sum(bit37(k)for k in names if k.startswith(s)or k=='gray'and 'grey'.startswith(s))
    bits={k:match(s)for k,s in strings.items()}
    top=np.array([1<<int(t)if t>=0 else 0 for t in e['top'].reshape(-1)],int)
    upper=np.array([int(np.bitwise_or.reduce([bits[k]for k in row]))for row in ids])
    actual=np.array([bits[int(k)]for k in z[:,11]])
    labels=1<<np.repeat(y,4)
    need(np.array_equal((upper&labels)>0,panel28(B35)['any0'])and np.array_equal((top&labels)>0,panel28(B35)['normal']),'reuse')
    need((top&~upper==0).all(),'support')
    out=dict(original=top.reshape(-1,4),first=actual.reshape(-1,4),bound=upper.reshape(-1,4))
    closed=panel28(B35)['clean'].reshape(-1,4)
    cases=[];rows=[]
    for t,x in enumerate(r):
        for j in range(4):
            a=4*t+j
            cases.append(dict(code=x['code'],view=j//2,order=j%2,dev=bool(mdev[t]),target=x['color'],
                 original=hues37(top[a]),first=hues37(actual[a]),bound=hues37(upper[a]),prefix='|'.join(strings[k]for k in ids[a]),
                 choices=pack37(ids[a]),closed=bool(closed[t,j])if mdev[t]else ''))
    for group,mask in [('development',mdev),('evaluation',~mdev)]:
        for method,H in out.items():
            b=H[mask];g=(1<<y[mask])[:,None]
            rows.append(dict(scope=group,method=method,n=len(b),questions=b.size,unmatched=int((b==0).sum()),
                 ambiguous=int(((b&(b-1))!=0).sum()),canBeOneColor=int((np.bitwise_and.reduce(b,1)>0).sum()),
                 four=int(((g&b)>0).all(1).sum()),questionsHit=int(((b&g)>0).sum())))
    log('support',len(z),len(z));archive20(T37,**out)
    return dict(ties=len(ties),prefixes={str(k):v for k,v in strings.items()},limit='English basic colors only. Upper allows independent tied-token choice and arbitrary completion. No new continuations, no model. Closed goals recorded for development only.'),cases,rows
if __name__=='__main__':stage37(T37,tokens37,SPEC37['outputs'],[L37],['p4535_bounds.py','p4534_behavior.py'])
