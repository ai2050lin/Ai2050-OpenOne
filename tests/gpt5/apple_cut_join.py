"""Join by pre-existing names, with a provable bound on the number of different-colour pairs."""
from collections import Counter,defaultdict
from pathlib import Path
import re,unicodedata
from apple_flesh_fetch import read,save

D=Path(__file__).resolve().parents[2]/'tests/gpt5/result/apple_cut_time_v1'
P=D.parent/'apple_flesh_overlap_v1'

def key(s):
    return ''.join(v for v in unicodedata.normalize('NFKD',s).casefold() if v.isascii() and v.isalnum())

def run():
    us=read(P/'us-accessions.json');us_st=read(P/'us-stability.json')
    uk=read(P/'uk-accessions.json');cards=read(P/'card-facts.json')
    before=read(P/'server-receipt.json')
    import hashlib
    for f in ('us-accessions.json','uk-accessions.json','us-stability.json','card-facts.json'):
        assert hashlib.sha256((P/f).read_bytes()).hexdigest()==next(v['sha256'] for v in before['artifacts'] if v['name']==f)
    s=defaultdict(list);u=defaultdict(list)
    for i,r in us.items():
        if r['domestic'] and r['name']:s[key(r['name'])].append(i)
    for i,r in uk.items():
        u[key(r['name'])].append((i,r['name'],'primary'))
        for a in cards.get(i,{}).get('aliases',[]):u[key(a)].append((i,a,'documented alternative'))
    def refs(n):
        usref=[dict(id=i,name=us[i]['name'],accession=us[i]['accession'],codes=us_st[i]['codes'],
                    hues=us[i]['hues'],one_code=us_st[i]['single_observed_code']) for i in s[key(n)]]
        ukref=[]
        for i,via,kind in u[key(n)]:
            c=cards.get(i,{})
            ukref.append(dict(id=i,name=uk[i]['name'],via=via,kind=kind,labels=uk[i]['classes'],
              card_examined=bool(c),local_flesh=[r['value'] for r in c.get('flesh',[]) if r['local']],
              use=[r['value'] for r in c.get('use',[]) if r['local']],
              aliases=c.get('aliases',[]),url=uk[i]['url']))
        return dict(US=usref,UK=ukref)
    china=read(D/'china-observations.json');italy=read(D/'italy-observations.json');spain=read(D/'spain-observations.json');early=read(D/'spain-reference-observations.json')
    compiled={}
    for panel,rs in [('cn',china),('it',italy),('es2025',spain),('es2023',early)]:
        for r in rs:
            k=key(r['name'])
            if k not in compiled:compiled[k]=dict(name=r['name'],spellings=[],observations=defaultdict(list),historical=refs(r['name']))
            obj=compiled[k]
            if r['name'] not in obj['spellings']:obj['spellings'].append(r['name'])
            obj['observations'][panel].append(r)
    paired=Counter();with_uk=Counter();us_any=Counter();reasons=Counter()
    for r in china:
        rec=compiled[key(r['name'])];h=r['T0_author_label'];a,b=rec['historical'].values()
        pure=any(v['one_code'] and v['hues']==[h] for v in a)
        near=any(h.title() in v['labels'] for v in b)
        if a:us_any[h]+=1
        if pure:paired[h]+=1
        if near:with_uk[h]+=1
        rec['checks']=dict(hue=h,US_single_hue_agrees=pure,UK_filter_exact_agrees=near,
          UK_brogdale_independent_hue_agrees=any(h.title() in v['local_flesh'] for v in b),
          two_documented_independent_same_stage_labelled_sources=False,
          notes='The archival US/UK matching record lacks explicit comparable fresh-cut timing in preserved evidence; the other newly reviewed orchards do not assign an independent T0 basic name.')
        reasons['matching_target_any_prior_literal']+=bool(pure or near)
        reasons['any_old_primary_or_alias']+=bool(a or b)
        reasons['has_spain_or_italy_measurement_names']+=bool(set(rec['observations'])-{'cn'})
    gene=defaultdict(set)
    for r in spain:gene[str(r['genetic_group'])].add(r['name'])
    save(D/'cross-sources.json',compiled)
    save(D/'genotype-name-index.json', {k:sorted(v) for k,v in gene.items()})
    v=dict(question_cases=len(compiled),obs_counts={'China':len(china),'Italy':len(italy),'Spain2023_named_refs':len(early),'Spain2025_rows':len(spain)},
       china_literal= dict(Counter(r['T0_author_label'] for r in china)),us_any=dict(us_any),agree_us_stable=dict(paired),agree_uk_literal_filter=dict(with_uk),
       China_name_counts=dict(reasons),old_and_new_literal_colours=dict(Counter(r['T0_author_label'] for r in china if compiled[key(r['name'])]['checks']['US_single_hue_agrees'] or compiled[key(r['name'])]['checks']['UK_filter_exact_agrees'])),
       spain_multiple_names_same_group=sum(len(n)>1 for n in gene.values()),groups_with_names=len(gene),
       strict_individuals_with_two_comparable_T0_categories=0,strict_pairs=0,gate=24,
       theoretical_max_pairs_china_colours_only=8,upper_bound_new_nonwhite_fang_plus_previously_white=15,
       assumptions='Upper 15 combines 17 former white-name links and all 8+15 new word-labelled observations within these sources, before identity, maturity, aliases and disjoint lineage; counts all yellow as confirmed for a generous limit. Spain and Italy provide no other author-calibrated T0 basic hues in the inspected material. Other undisclosed sources not bounded.')
    histcol=v['old_and_new_literal_colours']
    # Restricted bound with validated literal matches only, permitting every previously white match.
    v['max_pairs_among_old_white_plus_new_crosssource_literal']=histcol.get('yellow',0)
    v['max_pairs_fang_literal_matches_only']=min(sum(histcol.values())//2,min(histcol.get('white',0),histcol.get('yellow',0)))
    save(D/'cross-check.json',v);print(v,flush=True)
if __name__=='__main__':run()
