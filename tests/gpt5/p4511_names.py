"""Local metadata and sensitivity to spelling, common-name collisions and token lengths."""
from p4511_effects import *
import csv
from collections import defaultdict
import p4464_material as mat
MATERIAL=BASE11/'names'
NAMESPEC=dict(scope='Local USDA and P4476 only. Exact string collisions are not a guarantee of unambiguous names. No ground truth for fruit. Post hoc diagnostics only.',
    pool='b3f3ffa08d6a93dba02d337eda5990f53afc5f97e158b2b36d9e9d04eb958909',catalog='2a08310dfc2fd33dd441e935ed169ab680bcea367e7bb5fb6c11d450d0c0d0bf',
    code='c058c60ea9b327796fa853e142b0d2d9a2e3f22df14496e96f96a6879a832ddc',
    checks='Exact normalized common labels across all rows incl synonyms; USDA code/taxon and family. Predefine separately no competing USDA code, common names with two or more words, within-register token imbalance <=1 for both, no shared token across the two names of either species, nonwhite reference and exact-length pairs. No conclusions for <10 genera or <5 families.')
def collect(q):
    path=BASE11.parent/'p4476/inventory/local/pool.json'
    need(file_sha(path)==NAMESPEC['pool'] and file_sha(mat.USDA)==NAMESPEC['catalog'] and
           file_sha(Path(mat.__file__))==NAMESPEC['code'],'material')
    db={v['code']:v for v in read(path)}
    hits=defaultdict(set);labels={}
    with mat.USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for n,r in enumerate(csv.DictReader(f),2):
            c=mat.canon(r['Common Name'])
            if c:hits[c].add(r['Symbol'])
            if not r['Synonym Symbol']:labels[r['Symbol']]=(n,r['Common Name'],r['Family'],mat.binomial(r['Scientific Name with Author']))
    rows=testrows(q);result=[];tags=defaultdict(list)
    for i in range(0,680,8):
        one=[]
        for j in [i,i+2]:
            a,b0=rows[j:j+2];code=a['code'];ent=db[code]
            need(labels[code]==(ent['usda'],b0['noun'],a['family'],a['noun']) and b0['code']==code,'names')
            def ids(x):return [x['ids'][k] for k in x['spans']['N']]
            t=ids(a);u=ids(b0)
            need(all(ids(rows[j+offset])==t and ids(rows[j+offset+1])==u for offset in [4,680,684]),'lengths')
            alias=mat.canon(b0['noun']);other=sorted(hits[alias]-{code})
            one.append(dict(case=code,family=a['family'],taxon=a['noun'],common=b0['noun'],usdaRow=labels[code][0],
              conflictCodes=' '.join(other),words=len(alias.split()),taxonTokens=len(t),commonTokens=len(u),
              sharedTokens=len(set(t)&set(u)),reference=a['gold'],flowerSources=' '.join(sorted(ent['flower_sources']))))
        result+=one
        def spread(k):return abs(one[0][k]-one[1][k])
        n=max(spread('taxonTokens'),spread('commonTokens'))
        for key,value in dict(noCollision=all(not v['conflictCodes'] for v in one),
            multi=all(v['words']>=2 for v in one),balanced=n<=1,exact=n==0,
            noCommonToken=all(v['sharedTokens']==0 for v in one),nonwhite=one[0]['reference']!=9).items():
            tags[key].append(value)
    return result,{k:np.array(a) for k,a in tags.items()}
def run(q,log):
    rows,tags=collect(q);log('catalogue',1,3);summary={};tab=[]
    for k,ok in tags.items():
        families=len(set(fam(q)[ok]))
        s=summary[k]=dict(genera=int(ok.sum()),families=families,cells={})
        if ok.sum()<10 or families<5:continue
        for mode,panel in data07(D11):
            A=next(tensors(panel['ten']))[1]
            for j,frame in enumerate(FRAMES):
                for p,organ in enumerate(['flower','fruit']):
                    z=contrasts(q,A[j,:,p],ok)
                    name='_'.join([mode,frame,organ]);s['cells'][name]=z
                    tab.append(dict(panel=name,group=k,n=int(ok.sum()),families=families,receiver=z['receiver'][0],
                        donor=z['donor'][0],gap=z['gap'][0],low=z['gap'][1],high=z['gap'][2],passed=z['passed']))
    log('subsets',3,3)
    return summary,rows,tab
if __name__=='__main__':stage11(MATERIAL,run,NAMESPEC)
