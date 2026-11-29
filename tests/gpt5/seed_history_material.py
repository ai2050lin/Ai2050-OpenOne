"""Independent repeated colour records for mature lettuce and flax seeds from Wageningen CGN."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,re,hashlib
from urllib.parse import urlencode,urljoin,urlsplit
from urllib.request import urlopen
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_competition_material import OUT
from cgn_produce_colours import sheets,BASE
from fruit_history_match import alias
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha,digest
from fruit_history_sources import read
from real_object_color_material import write_lines,COLORS
from fruit_history_match import DEST as OLD_MATCH
from itertools import combinations

DEST=OUT/'seed-reference'
def download(token):
    checked_dir(DEST,128*2**20,operation='真实种子跨年颜色来源下载')
    c=Client(token_file=token);q=[]
    for term in ('生菜种子','莴苣种子','亚麻籽颜色','lettuce seed','flax seed','种子色'):
        x=c.request('/runs?'+urlencode({'q':term,'limit':25}));q.append(dict(term=term,total=x['total'],ids=[r['id'] for r in x['items']]))
    save(DEST/'history.json',q);refs={}
    for crop,index in [('lettuce','06'),('flax','03')]:
        page=urljoin(BASE,'DownloadCnr'+index+'.htm')
        with urlopen(page,timeout=45) as resp:body=resp.read()
        links=re.findall(r'<a[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>',body.decode('latin1'),re.I|re.S)
        for tag in ('passport data','seed color'):
            url=urljoin(page,next(u for u,n in links if re.sub('<[^>]*>','',n).strip().lower()==tag))
            assert urlsplit(url).hostname=='cgn.websites.wur.nl'
            path=DEST/Path(urlsplit(url).path).name
            if not path.is_file():
                with urlopen(url,timeout=60) as response:raw=response.read(20*2**20)
                assert len(raw)<20*2**20;path.write_bytes(raw)
            refs[crop+'/'+tag]=dict(page=page,page_sha=hashlib.sha256(body).hexdigest(),url=url,file=path.name,sha=file_sha(path))
            if tag=='seed color':
                book=sheets(path);print(crop,'methods',book['methods'][:8],'example experiment',book['experiments'][:2],'data first',list(book['data'][0][1].items())[:4],flush=True)
    save(DEST/'sources.json',refs)
SCALES={'M-0291':{'1':'white','2':'black'},'M-1066':{'1':'white','2':'yellow','3':'black'},
        'M-0568':{'1':'yellow','3':'brown','5':'brown','7':'brown','9':'green'}}
def select():
    sources=read(DEST/'sources.json');obs=[];names={};excluded=Counter()
    for crop in ('lettuce','flax'):
        def book(key):
            q=sources[crop+'/'+key];p=DEST/q['file'];assert file_sha(p)==q['sha'];return sheets(p)
        passport=book('passport data')['data'];head=passport[0][1]
        acc=next(k for k,v in head.items() if v=='ACCENUMB');nm=next(k for k,v in head.items() if v=='ACCNAME')
        for _,row in passport[1:]:
            if row.get(acc):names[row[acc]]=row.get(nm,'')
        wb=book('seed color');data=wb['data'];methods=data[0][1];trials=data[1][1]
        years={r['A']:r.get('B') for _,r in wb['experiments'][1:]}
        assert set(methods.values())<=SCALES.keys()
        for i,row in data[2:]:
            for col,raw in row.items():
                if col=='A':continue
                year=years[trials[col]];c=SCALES[methods[col]].get(raw)
                if not (year and re.fullmatch(r'\d{4}',year) and c):excluded[crop+'/ambiguous or undated']+=1;continue
                k=row['A']
                obs.append(dict(case_id=crop+'/'+k+'/'+trials[col],id=k,name=names.get(k,''),alias=alias(names.get(k,'')) or k,crop=crop,experiment=trials[col],year=int(year),cell=col+i,code=raw,method=methods[col],color=c))
    assert len(obs)==len({r['case_id'] for r in obs})
    write_lines(DEST/'source-cells.jsonl',obs)
    old=read(OLD_MATCH/'pairs-before-outcomes.json');taken={m['id'] for p in old for m in p['members']};oldtrials={m['experiment'] for p in old for m in p['members']};oldnames={m['alias'] for p in old for m in p['members']}
    byid=defaultdict(list);counts=defaultdict(Counter);selfcounts=defaultdict(Counter)
    for r in obs:byid[r['id']].append(r);counts[r['crop'],r['year']][r['color']]+=1;selfcounts[r['id'],r['year']][r['color']]+=1
    pool=defaultdict(list)
    for r in obs:
        if r['id'] in taken or r['alias'] in oldnames or r['experiment'] in oldtrials or not re.fullmatch('CGN[0-9]{5}',r['id']):continue
        past=[x for x in byid[r['id']] if x['year']<r['year']]
        if not past:continue
        last=max(x['year'] for x in past);prior=[x for x in past if x['year']==last]
        hues={x['color'] for x in prior}
        if len(hues)!=1:continue
        ref=Counter()
        for (crop,year),hist in counts.items():
            if crop==r['crop'] and year<r['year']:ref+=hist-selfcounts[r['id'],year]
        if ref.total()<10:continue
        # Later colour is deliberately excluded from the candidate representation.
        entry={k:r[k] for k in ('id','crop','case_id','alias','experiment','year','name')}
        entry.update(prior=next(iter(hues)),prior_rows=[x['case_id'] for x in prior],prior_year=last,crop_prior=min(COLORS,key=lambda v:(-ref[v],COLORS.index(v))))
        pool[r['crop'],r['experiment']].append(entry)
    edges=[(a,b) for g in pool.values() for a,b in combinations(g,2) if a['prior']!=b['prior'] and a['id']!=b['id'] and a['alias']!=b['alias']]
    # Round-robin over independent trials and crops; never score a future seed colour to pick a pair.
    best=[];objective=(-1,-1,-1)
    for seed in range(5):
        opts=sorted(edges,key=lambda p:digest([seed,p[0]['case_id'],p[1]['case_id']]))
        seen=set();picked=[];tr=Counter();cr=Counter()
        while opts and len(picked)<24:
            a,b=min(opts,key=lambda p:(tr[p[0]['experiment']],cr[p[0]['crop']]))
            picked.append([a,b]);tr[a['experiment']]+=1;cr[a['crop']]+=1
            for x in (a,b):seen.update((x['id'],x['alias']))
            opts=[p for p in opts if all(x['id'] not in seen and x['alias'] not in seen for x in p)]
        score=(len(picked),len(tr),min([cr[c] for c in ('lettuce','flax')]))
        if score>objective:objective=score;best=picked
    pairs=[dict(id=digest(['seed3146',a['case_id'],b['case_id']])[:16],members=[a,b]) for a,b in best]
    save(DEST/'pairs.json',pairs)
    future={r['case_id']:r for r in obs};later=[dict(pair=p['id'],case_id=m['case_id'],actual=future[m['case_id']]['color'],older=m['prior']) for p in pairs for m in p['members']]
    write_lines(DEST/'later.jsonl',later)
    result=dict(eligible=len(pairs)==24 and objective[1]>=6,pairs=len(pairs),trials=objective[1],opportunities=len(edges),raw_n=len(obs),excluded=excluded,crops=Counter(p['members'][0]['crop'] for p in pairs),later_matches=sum(r['actual']==r['older'] for r in later),pair_sha=digest(pairs),rule='Preserve 24 pairs and >=6 new field trials. Mature seed colour, same crop and target trial within each pair, different strictly earlier mature seed colours. Green includes olive green in flax; brown includes light/dark brown. Variegated excluded; selected panel is retrospective and balanced on histories.')
    save(DEST/'panel.json',result);print(result)

if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:download(sys.argv[1])
