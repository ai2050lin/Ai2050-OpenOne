"""Enumerate all clean cross-register names and competing flowers without consulting outputs."""
import p4524_base
from p4535_sources import *
import itertools
def histories35():
    _,seen=history25()
    sources={}
    for r in [inv.p.BASE/'natural/local',*[olddir(x)for x in HIST15]]:
        files15(r,['questions.json'])
        for v in read(r/'questions.json')['cases']:seen.add(inv.mat.canon(v['noun']))
        sources[str(r.relative_to(R15.parent))]=file_sha(r/'questions.json')
    for v in docs31():seen.add(inv.mat.canon(v['name']))
    return seen,sources
def safe35(tok,name,common=False):
    if name!=name.strip()or not re.fullmatch("[A-Za-z][A-Za-z' -]{1,58}",name):return ()
    canon=inv.mat.canon(name)
    if inv.mat.cue(name if common else '', ''if common else name) or set(canon.split())&set(inv.HUES):return ()
    if not common and re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',name.lower()):return ()
    seq=tok.encode(name,add_special_tokens=False).ids
    if len(seq)>15 or tok.decode(seq)!=name:return ()
    return tuple(seq)
def aliases35(q,log):
    seen,history=histories35();prior={x['code']:x for x in readcsv16(M31)}
    old={x['family'] for x in prior.values()};allf=prev27()[0]
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));canon=inv.mat.canon
    new=[];choices={};allgen=defaultdict(list)
    source=readcsv16(U35)
    for v in source:
        c=v['code'];t=v['taxon']
        if v['ok']!='True':continue
        a=safe35(tok,t)
        if not a:continue
        opts={}
        for w,k,i in json.loads(v['aliases']):
            b=safe35(tok,w,k!='syn')
            if not b or set(canon(w).split())&set(canon(t).split())or set(a)&set(b):continue
            clean=c not in prior and canon(t)not in seen and canon(w)not in seen
            opts.setdefault(canon(w),(w,k,i,clean,b))
        fam=v['family'];j=len(new);allgen[(fam,v['genus'])].append(j)
        choices[j]=(set(a),[(w,k,i,fresh,set(seq))for w,k,i,fresh,seq in opts.values()])
        new.append(dict(code=c,taxon=t,family=fam,genus=v['genus'],color=v['color'],strong=v['strong']=='True',
            cross=v['cross']=='True',conservative=v['conservative']=='True',in34=c in prior,out34=fam not in old,
            out27=fam not in allf,unasked=canon(t)not in seen and c not in prior,
            aliases=json.dumps(list(opts.values()),ensure_ascii=False,separators=(',',':'))))
    log('names',1,2)
    rows=[];pairs=[]
    for group,ids in sorted(allgen.items()):
        for i,j in itertools.combinations(ids,2):
            a,A=choices[i];b,B=choices[j];u=new[i];v=new[j]
            diff=u['color']!=v['color']
            valid=[[k for k in l if not (a|b)&k[4]]for l in [A,B]]
            both=all(valid);common=all(any(k[1]!='syn'for k in z)for z in valid)
            fresh=all(any(k[3]for k in z)for z in valid)
            pairs.append((i,j,diff,both,common,fresh))
    P=np.asarray(pairs,dtype=int);i,j=P[:,:2].T;D,has,com,fresh=P[:,2:].T.astype(bool)
    def both(k):
        x=np.array([v[k]for v in new]);return x[i]&x[j]
    exists=np.ones(len(i),bool)
    for grade,sel in [('any',exists),('strong',both('strong')),('twoTables',both('cross')),('conservative',both('conservative'))]:
        for scope,ids in [('all',exists),('out34',both('out34')),('out27',both('out27'))]:
            for key,val in [('taxonOnly',exists),('dual',has),('dualCommon',com),('newDual',fresh),('newTaxon',both('unasked'))]:
                for use in [True,False]:
                    s=sel&ids&val&(D==use);members=set(P[s,:2].ravel())
                    rows.append(dict(grade=grade,scope=scope,mode=key,different=use,pairs=int(s.sum()),species=len(members),
                                genera=len({(new[z]['family'],new[z]['genus'])for z in members}),families=len({new[z]['family']for z in members})))
    primary=next(t for t in rows if t['grade']=='conservative' and t['scope']=='out34' and t['mode']=='newDual' and t['different'])
    archive20(A35,pairs=P)
    log('pair census',2,2)
    return dict(history=history,roster=len(new),target=primary,gate=primary['genera']>=20 and primary['families']>=10,
        limit='Pair-specific choice from all eligible USDA/NCSU aliases. Exposure means indexed question records only. Maximal descriptive supply, not confirmation of alias usage or independence. out27 denotes outside P4527 seen families, excluding all 3 reserved families. No scores.'),new,rows
if __name__=='__main__':
    stage35(A35,aliases35,SPEC35['eligibility'],[U35],['p4535_sources.py','p4525_base.py','p4527_base.py','p4464_material.py'])
