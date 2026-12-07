"""Independent material check against archived species records, tokenizer offsets and integer packing."""
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from tokenizers import Tokenizer

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
import fruit_index_strata as study


def main():
    p=study.OUT
    raw={}
    for f in (study.prev.OUT/'public-source-facts.zip',p/'new-source-facts.zip'):
        with ZipFile(f) as sources:
            for name in sources.namelist():
                record=json.loads(sources.read(name))
                assert record['taxon'] not in raw
                raw[record['taxon']]=record
    report=study.read(p/'conclusion.json')
    opts=study.lines(p/'case_results.jsonl')
    qs=study.lines(p/'questions.jsonl')
    templates={(q['mode'],q['frame']):q for q in qs}
    tok=Tokenizer.from_file(str(study.prev.previous.MDL/'tokenizer.json'))
    for r in opts:
        source=raw[r['taxon']]
        assert r['genus']==r['taxon'].split()[0] and source['gbif_match']['status']=='ACCEPTED'
        assert source['gbif_match']['family']==r['family']
        assert set(r['colors'])=={study.bot.MAPPING[c] for c in source['fields']['Fruit Color']}
        assert r['alias'] in source['aliases']
        assert study.bot.norm(r['alias']) in {study.bot.norm(t['name']) for t in source['english']}
        for mi,mode in enumerate(('common','latin')):
            name=r['alias' if mi==0 else 'taxon']
            for fr in (0,1):
                q=templates[mode,fr]
                before,after=q['actual_input'].split('\nPlant: ')
                tail=after[len(q['display']):]
                a=len(before+'\nPlant: ');b=a+len(name)
                encoded=tok.encode(before+'\nPlant: '+name+tail,add_special_tokens=False)
                assert sum(l<b and h>a for l,h in encoded.offsets)==r['lengths'][mi][fr]
    edges=set()
    for a,b in combinations(opts,2):
        if (a['genus']!=b['genus'] and a['family']==b['family'] and a['words']==b['words'] and
                a['lengths']==b['lengths'] and len(a['colors'])==len(b['colors']) and ('red' in a['colors'])!=('red' in b['colors'])):
            edges.add(tuple(sorted((a['genus'],b['genus']))))
    vertices=sorted({v for e in edges for v in e})
    if edges:
        A=np.array([[int(v in e) for e in sorted(edges)] for v in vertices],dtype=float)
        solution=milp(-np.ones(len(edges)),integrality=np.ones(len(edges)),bounds=Bounds(0,1),constraints=LinearConstraint(A,0,1))
        assert solution.success and solution.mip_gap==0
        optimum=round(-solution.fun)
    else:optimum=0
    assert len(edges)==report['edges'] and optimum==report['max_pairs']
    save=dict(species_files=len(raw),verified_alias_rows=len(opts),four_prompt_lengths_per_row=True,independent_edges=len(edges),integer_optimum=optimum)
    study.save(p/'verification.json',save);print(save)


if __name__=='__main__':main()
