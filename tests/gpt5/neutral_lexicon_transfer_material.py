"""Bind the open-request word lists to original question boundaries without reading held scores."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from tokenizers import Tokenizer
from neutral_request_material import D as SOURCE, PREVIOUS, TARGET, ROOT, MODEL, Client, read, save, file_sha, lines, checked_dir

D=SOURCE.parent/'neutral_matched_lexicon_transfer_v1'
METHOD='neutral-matched-request-lexicon-transfer.v1'
TITLE='按关联词请求匹配后，细色词的同物优势是否超过非色词'


def prepare(token):
    checked_dir(D,1024**3,operation=TITLE)
    c=Client(token_file=token);hits=[]
    for field,term in [('method',METHOD),('q','非色词'),('q','开放请求'),('q','物名配对'),('q','细色词')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(field=field,term=term,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    parents={}
    for folder,names in [(SOURCE,['transfer-lexicons.json','capacity.json','conclusion.json','next-history.json','word-bank.json']),
                         (PREVIOUS,['population.json','protocol.json','conclusion.json','match-audit.json']),
                         (TARGET,['questions.jsonl','capture.json','protocol.json','case_results.jsonl',*read(TARGET/'capture.json')['files']])]:
        old=read(folder/'server-receipt.json');v=c.request('/runs/'+old['run_id']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==old['receipt_sha256']
        hs={a['name']:a['sha256'] for a in v['artifacts']}
        for n in names:assert file_sha(folder/n)==hs[n],(folder,n)
        parents[folder.name]=dict(run=old['run_id'],receipt=v['receipt_sha256'],files={n:hs[n] for n in names})
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=parents,prior=read(SOURCE/'next-history.json')))
    transfer=read(SOURCE/'transfer-lexicons.json');pop=read(PREVIOUS/'population.json')
    assert transfer['family_pairs_source']==file_sha(PREVIOUS/'population.json')
    groups=transfer['groups'];words=sorted(transfer['features']);qs=lines(TARGET/'questions.jsonl');tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    eligible_title=[i for i in range(13) if all(len(transfer['features'][g[i]]['upper'])==1 for g in groups.values())]
    assert len(qs)==312 and len(words)==52 and len(groups['fine'])==13
    total=0
    for q in qs:
        for w in words:
            f=transfer['features'][w]
            for text,ids in [(w,[f['id']]),(w.title(),f['upper'])]:
                assert tk.encode(q['actual_input']+text,add_special_tokens=False).ids==q['input_ids']+ids,(q['case_id'],text)
                total+=1
    pairs=pop['pairs'];subjects=[k for a,b in pairs for k in (a,b)]
    assert len(set(subjects))==42 and all(pop['table'][k]['held'] and not pop['table'][k]['fit'] for k in subjects)
    save(D/'material-preview.json',dict(status='material_only',groups=groups,eligible_title=[groups['fine'][i] for i in eligible_title],families=len(subjects),
         pairs=len(pairs),strata=len(pop['active_strata']),fit=sum(r['fit'] for r in pop['table'].values()),prefixes=len(qs),words=len(words),
         verified_appends=total,lexicon_sha=file_sha(SOURCE/'transfer-lexicons.json'),pairs_sha=transfer['family_pairs_source'],held_scores_scored=False))
    print(total,'complete token-sequence checks,',len(eligible_title),'secondary title words,',len(pairs),'open historical pairs',flush=True)


if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
