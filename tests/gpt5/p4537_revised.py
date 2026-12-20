"""Fixed name eligibility and witnesses, no model output. Distinguish a set of 2 from two separate identities."""
import p4524_base
from p4537_repair import *
F37=R37/'revised'
import itertools
NEW37=dict(rule=SPEC37['supply'],extra='Repaired P4537 species-rank name index. Retain old eligibility gates. No dictionary extras or edits to accepted-name map. Search every allowed alias per plant and retain first valid witness per genus per scope. Same label means identical full set. Two sets disjoint. Count genera only once. Unasked names means both names missing in indexed history, code outside P4534. Strict fresh adds absence of all catalog aliases. Mask excludes P4527 reservation families.')
def roster37(q,log):
    seen,source=histories35();catalog={v['code']:v for v in readcsv16(U37)}
    old={v['code']:v for v in readcsv16(M31)};families={v['family']for v in old.values()}
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));canon=inv.mat.canon
    roster=defaultdict(list);cases=[];rows=[];record=[];keys=['explicit','two']
    base=list(catalog.values())
    for v in base:
        if v['allowed']!='True'or not any(int(v[k])for k in keys):continue
        name=v['taxon'];u=safe35(tok,name)
        if not u:continue
        c=v['code'];aliases=json.loads(catalog[c]['aliases']);available={}
        for w,k,line in aliases:
            s=safe35(tok,w,k!='syn')
            if not s or set(canon(w).split())&set(canon(name).split())or set(u)&set(s):continue
            available.setdefault(canon(w),(w,k,line,set(s),canon(w)not in seen))
        clear=(c not in old and canon(name)not in seen)
        fresh=clear and not any(canon(w)in seen for w,_,_ in aliases)
        t=[v,set(u),list(available.values()),clear,fresh]
        roster[v['family'],v['genus']].append(t)
        record.append(dict(code=c,name=name,aliases=len(available),unasked=clear,fresh=fresh,out=v['family']not in families))
    log('names',len(record),len(base))
    def witness(pool,view,key,left,right):
        by=defaultdict(list)
        for v,t,opts,u,f0 in pool:
            if not int(v[key]):continue
            if view in ['unasked','fresh'] and not u:continue
            if view=='fresh' and not f0:continue
            keep=[o for o in opts if view not in ['unasked','fresh']or o[-1]]
            if not keep and view!='taxon':continue
            by[int(v[key])].append((v['code'],t,keep))
        for c,r in sorted(by.items()):
            if len(r)<left:continue
            for d,s in sorted(by.items()):
                if c&d or len(s)<right or left==right and c>d:continue
                for L in itertools.combinations(r,left):
                    for R in itertools.combinations(s,right):
                        cells=L+R;names=[x[0]for x in cells]
                        if view=='taxon':return names,[],c,d
                        forbidden=set.union(*(x[1]for x in cells))
                        choices=[[o[0]for o in z if not forbidden&o[3]]for _,_,z in cells]
                        for combo in itertools.product(*choices):
                            if len({canon(t)for t in combo})==len(combo):return names,list(combo),c,d
    for key in keys:
        for view in ['taxon','dual','unasked','fresh']:
            for l,r in [(1,1),(2,1),(2,2)]:
                mode=str(l)+'+'+str(r);res=[]
                for (family,gen),group in sorted(roster.items()):
                    if len(group)<l+r:continue
                    found=witness(group,view,key,l,r)
                    if not found:continue
                    codes,aliases,c,d=found
                    res.append(dict(level=key,view=view,mode=mode,family=family,genus=gen,out=family not in families,
                        c=hues37(c),d=hues37(d),codes=pack37(codes),aliases=pack37(aliases)))
                cases.extend(res)
                for target in ['all','outside']:
                    subset=[v for v in res if target=='all'or v['out']]
                    rows.append(dict(level=key,view=view,mode=mode,scope=target,genera=len(subset),families=len({r['family']for r in subset})))
        log(key,keys.index(key)+1,len(keys))
    return dict(rule=NEW37,history=source,index=digest(record),eligible=len(record),gate=all(v['genera']>=20 and v['families']>=10 for v in rows if v['level']=='two'and v['view']=='fresh'and v['scope']=='outside')),cases,rows
if __name__=='__main__':stage37(F37,roster37,NEW37,[U37,M37],['p4537_repair.py','p4537_labels.py','p4535_aliases.py','p4536_lexicon.py'])
