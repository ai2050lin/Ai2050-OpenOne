"""Post-freeze scope review and private submission of identical native outputs plus review notes."""
from collections import Counter
from pathlib import Path
import shutil
import object_colour_matched_routes as study


def review():
    root=study.OUT
    study.checked_dir(root,180*2**20,operation='同类物对终审')
    assert study.read(root/'browser-check.json')['errors']==[]
    r=study.lines(root/'case_results.jsonl')
    m=study.read(root/'material-freeze.json')
    bykey={x['key']:x for x in m['items']}
    human=[p for p in r if p['panel']=='human_broad']
    breakdown=[]
    for f in (0,1):
        counts=Counter()
        for p in human:
            z=p['frames'][f]
            if z['first']==p['refs']:state='both_colours_correct'
            elif any(w not in study.COLORS for w in z['first']):state='at_least_one_nonpalette_first_token'
            else:state='both_tokens_are_colours_but_reference_mismatch'
            counts[state]+=1
        assert sum(counts.values())==len(human)
        breakdown.append(dict(counts))
    pairs=[p for p in r if p['panel']=='photo_parent']
    observed={tuple(p['nouns']) for p in pairs}
    assert observed=={('broccoli','cauliflower'),('banana','basil')}
    scopes=[]
    for p in pairs:
        scopes.append(dict(keys=p['keys'],definitions=[bykey[k]['definition'] for k in p['keys']],
            interpretation=('banana.n.01 denotes the whole herb. The prompt does not disambiguate whole plant from its usually yellow fruit. The photograph labels carry no matched organ field.'
                            if 'banana' in p['nouns'] else 'Both senses denote plants. The colour assertion is most readily interpreted for their edible heads; images and bare-name questions do not explicitly restrict the organ.'),
            independently_certified_physical_pair=False))
    details=dict(stage='secondary audit after frozen scoring; changes no selection, thresholds or scores',
        human_data='CoDa human annotators rated the supplied eleven colours. These are external rating distributions, not spontaneous human answers. Both model prompts have no colour options.',
        source='https://aclanthology.org/2021.emnlp-main.63/',first_token_breakdown=breakdown,photo_scope=scopes,
        limit='These records have unrestricted first tokens. A colon is not evidence that the subsequent complete answer would be wrong.',
        related_archive=study.read(root/'centre-search.json')['parents'])
    study.save(root/'scope-review.json',details)
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'runtime.log':'log','native-values.jsonl':'native_field','projection-coefficients.npz':'reproducibility',
           'material-freeze.json':'reproducibility','pairs-3d.html':'derived','preflight.json':'reproducibility',
           'registration.json':'reproducibility','centre-search.json':'reproducibility','browser-check.json':'reproducibility','scope-review.json':'reproducibility'}
    original=Path(study.__file__)
    for p,role in [(original,'script'),(original.with_suffix('.html'),'reproducibility'),(Path(__file__),'script'),
                   (study.SIB/'wordnet.zip','reproducibility'),(study.SIB/'wordnet-license.txt','reproducibility'),
                   (study.SIB/'matching-before-outcomes.json','reproducibility')]:
        shutil.copyfile(p,root/p.name);files[p.name]=role
    study.save(root/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    cli=study.Client(study.CENTER,token_file=study.TOKEN_FILE)
    receipt=cli.submit(study.RUN,root/'archive-files.json','completed','无选项等长跨物体探索；保留原生值、两式首词、照片部位争议及未过门原因。')
    study.readback(study.Center(study.CENTER,study.TOKEN_FILE),root,study.RUN,receipt)
    print('Verified',len(receipt['artifacts']),flush=True)


if __name__=='__main__':review()
