"""P4453 local tables and cross-checks. No new forward pass."""
from pathlib import Path
from fractions import Fraction as F
import csv,io,json
import numpy as np
import p4453_local as base
from p4443_restore import read, file_sha, need, check_write, freeze

OUT=base.OUT
HEAD=OUT/'readout/local'


def csv_output(filename,records):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
    p=OUT/filename
    if not p.exists():
        with p.open('xb') as f:f.write(b.getvalue().encode('utf-8-sig'))
    need(p.read_bytes()==b.getvalue().encode('utf-8-sig'),'CSV drift')
    return file_sha(p)


def summary():
    check_write(OUT,16*2**20)
    for directory,sha in [(base.DEST,'89ccb1055d7dec078d9d9aff08f28748da61ea4077f7cbf71ea714f02524817d'),
        (OUT/'tokens/local','7fcc6d93b0e0d5a2838a527b69d77116eb693b20820d99099dd4df9fe81818f6'),
        (HEAD,'7409d2659031a82a3171e9129b650b31ccba0a7f9b36d8e46ee7ee3a7ce78c6e')]:
        idx=read(directory/'index.json')
        need(file_sha(directory/'index.json')==sha and idx['state']=='completed','index')
        for key,h in idx.get('files',{'bounds.json':idx.get('sha256')}).items():
            need(file_sha(directory/key)==h,'result checksum')
    source=read(base.SOURCE/'questions.json')
    name={p['item']:p['noun'] for p in source['cases']}
    lab={p['case_id']:i for i,p in enumerate(source['cases'])}
    ref=read(base.DEST/'conclusion.json')
    led=read(HEAD/'conclusion.json')['conditions']
    tok=read(OUT/'tokens/local/bounds.json')['conditions']
    fields=read(base.DEST/'layers.json')
    with np.load(HEAD/'last_readout.npz') as z:
        ids=z['ids'].tolist()
        scores=z['logits'].astype(float)
        gap=scores[:,ids.index(1151)]-scores[:,ids.index(5782)]
        sampled=z['observed']
        for n,group in enumerate(source['design']['choices']):
            vals=scores[:,[ids.index(t) for t in group]]
            need(np.max(abs(np.logaddexp.reduce(vals,axis=1)-sampled[:,n]))<1e-5,'group scores')
        for j in (0,1):
            for i,row in enumerate(sampled):
                t=int(row[11+j])
                if t in ids:need(scores[i,ids.index(t)]==row[13+j],'direct colour token')
    scope=[]
    pairs=[]
    paths=[]
    layer_rows=[]
    for key,info in ref['conditions'].items():
        for p in info['pairs']:
            x,y=[lab[k] for k in p['rows']]
            labels={label+'_'+role:(ref['colors'][idx] if idx!=-1 else 'unscored')
                for label in ('gold','emitted','group') for role,idx in zip(('skin','flesh'),p[label])}
            pairs.append(dict(condition=key,item=p['item'],noun=p['noun'],genus=p['genus'],stage=p['stage'],
                **labels,red_minus_white_skin=gap[x],red_minus_white_flesh=gap[y],difference=gap[x]-gap[y]))
        for subset,t in info['panels'].items():
            cols={k+'_'+label:(v[label] if label!='same' else len(v[label])) for k,v in t['order'].items()
                for label in ['valid','maximum','same']}
            cols.update({m+'_'+k:v[k] for m,v in t['transfer'].items() for k in ['hits','valid','both','rmse']})
            cols.update(raw_top2_matched_floor=None,raw48_matched_floor=None,raw48_nouns=None)
            if subset in led[key]['contrasts']:
                u=led[key]['contrasts'][subset]['equal']
                cols.update(raw_top2_matched_floor=float(F(tok[key][subset]['colour_length']['score_error_lower_bound'])),
                    raw48_matched_floor=float(F(u['floor'])),raw48_nouns=' | '.join(name[k] for k in u['items']))
                for mode,record in led[key]['contrasts'][subset].items():
                    # Independent float64 pairwise span on BF16 values, exact at these scales.
                    shifts={i:scores[lab[info['pairs'][i]['rows'][0]]]-scores[lab[info['pairs'][i]['rows'][1]]]
                        for i in t['items']}
                    maximum=max(np.ptp(shifts[i]-shifts[j]) for i in t['items'] for j in t['items']
                                if mode=='any' or info['pairs'][i]['length']==info['pairs'][j]['length'])
                    need(F(float(maximum))==F(record['interaction']),'raw span')
                    need(F(record['floor'])>=F(tok[key][subset]['colour'+('_length' if mode=='equal' else '')]['score_error_lower_bound']),
                         'censored lower bound')
            scope.append(dict(condition=key,subset=subset,items=len(t['items']),genera=len(set(t['gens'])),
                              correct_pairs=len(t['both_correct']),**cols))
        for tag,record in led[key]['examples'].items():
            first,second=map(int,tag.split('_'))
            values=[gap[lab[k]] for i in (first,second) for k in info['pairs'][i]['rows']]
            need(values==record['individual_gaps'],'red/white token identity')
            contributions=record['by_boundary']
            for i,v in enumerate(contributions):
                paths.append(dict(condition=key,object_A=name[first],object_B=name[second],
                    boundary=i,block=('embedding' if i==0 else str(i-1)),common_scale_increment=v,
                    cumulative=sum(contributions[:i+1]),exact_observed=record['observed'],
                    variable_scale=record['variable_scale_term'],numeric=record['numerical_remainder']))
        for l in fields:
            for subset,v in l['conditions'][key].items():
                layer_rows.append(dict(condition=key,subset=subset,boundary=l['layer'],rms=v['shift_rms'],
                    equal_length_fraction=v['within_length_fraction'],**v['heldout_relative_rmse']))
    tables={}
    for fn,table in [('pairs.csv',pairs),('summary.csv',scope),('path.csv',paths),('field.csv',layer_rows)]:
        tables[fn]=dict(rows=len(table),sha256=csv_output(fn,table))
    files=[p for p in OUT.rglob('*') if p.is_file() and p!=OUT/'status.json']
    files.extend(base.HERE.glob('*4453*.py'))
    obj=dict(scope=base.NOTE,archive='skipped by user',run_id=None,independent_review=False,
        tables=tables,preflight_ids=[read(d/'preflight.json')['preflight_id'] for d in (OUT,OUT/'tokens',OUT/'readout')],
        checksums={p.relative_to(base.archive.ROOT).as_posix():file_sha(p) for p in files},
        limitations='Post-selected examples. 248 BF16 readouts from stored prompt states, 0 new transformer passes or edits. '
        'Shared GPU counter unavailable. Use p4453_verify.py for integer JSON keys. Two original fixture errors preserved with corrected runs.')
    freeze(OUT/'status.json',obj)
    print(tables)


if __name__=='__main__':summary()
