from p4798_freeze import *
from scipy.stats import binomtest
from scipy.special import expit
def table(name,rows):save(atlas/(name+'.csv'),rows)
def groupids(d,b):
    found=set();groups=collections.defaultdict(list)
    for pair,i in enumerate(d['pairs']):
        x=b[i];fam=x['family']
        groups['all'].append(pair)
        if x['label']==b[i+1]['label']:
            groups['same'].append(pair);continue
        groups['distinct'].append(pair)
        if x['food'] or x['seenFamily'] or x['old']:
            groups['priorOrFood'].append(pair);continue
        groups['unseen'].append(pair)
        if fam not in found:
            found.add(fam);groups['primary'].append(pair)
            if x['fresh']:groups['fresh'].append(pair)
    return groups
def extraids(b,d):
    chosen=[];seen=set()
    for j in range(0,len(b),2):
        a,c=b[j:j+2];u,v=d['seq'][j:j+2];s,t=d['spans'][j:j+2]
        if a['family']in seen or not(valid(a) and valid(c) and len(u)==len(v) and s==t and u[:s[-1]+1]==v[:s[-1]+1]):continue
        seen.add(a['family']);chosen.append(j)
    return chosen
def tally(z):
    a=np.array(z,int)
    if len(a)==0:return {}
    win=int(sum(a[:,0]>a[:,1]));loss=int(sum(a[:,0]<a[:,1]))
    return dict(n=len(a),oppose=a.sum(0).tolist(),win=win,loss=loss,p=float(binomtest(win,win+loss).pvalue if win+loss else 1.),delta=(win-loss)/len(a))
