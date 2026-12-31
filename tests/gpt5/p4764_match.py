"""Uses baseline logits, sequence and prespecified roles only. No ablation values."""
from p4764_panel import *
def match(rows,doc,top,prob):
    candidates=defaultdict(lambda:defaultdict(list));compare=defaultdict(list)
    a=defaultdict(list)
    for i,r in enumerate(rows):a[r['family']].append(i)
    seq=doc['seq']
    def offer(name,i,j):
        assert rows[i]['family']==rows[j]['family']
        if len(seq[i])!=len(seq[j]) or seq[i][-1]!=seq[j][-1]:return
        gap=abs(float(prob[i])-float(prob[j]))
        if top[i]!=top[j] or gap>.05:return
        candidates[name][rows[i]['family']].append([gap,i,j])
    congruence=[]
    for fam,u in a.items():
        i=u[0]
        if fam.startswith('obj/'):
            for b in [i,i+6]:
                offer('agree',b,b+1)
                offer('conflict',b+2,b+5);offer('conflict',b+4,b+3)
                for j in [b+2,b+4]:offer('switch',j,j+1)
                offer('distractor',b+2,b)
            v=int(top[i+12])
            for j in u[-2:]:
                congruence.append([j,i+12,int(v==doc['literal'][j])])
                offer('tagVsPlain',j,i+12)
        elif fam.startswith('lex/'):
            for j in range(3):
                b=i+2*j
                offer(['word','answer','response'][j],b,b+1)
                if j<2:offer('instruction',b,b+1)
            offer('frame',i,i+2)
        else:offer('prefix',i,i+1)
    result={name:[min(v)[1:]for v in candidates[name].values()] for name in ['agree','conflict','switch','distractor','tagVsPlain','word','answer','response','instruction','frame','prefix']}
    return dict(pairs=result,baselineAgreement=congruence)
