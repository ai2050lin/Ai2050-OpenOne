"""Collect per-model records. Keep matched and unconditional denominators separate."""
from p4789_results import *
if __name__=='__main__':
    book={}
    for tag in MODELS:
        p=R/tag
        st=read(p/'stats.json')
        book[tag]=dict(contrasts=st,coverage=read(p/'coverage.json'),atlas=read(atlas/(tag+'.json')),direction=read(atlas/(tag+'_readout.json')))
    with (R/'case_results.jsonl').open('wb') as stream:
        for tag in MODELS:stream.write((R/tag/'case_results.jsonl').read_bytes())
    common=sorted(set.intersection(*(set(v['contrasts']['fresh']['matched'])for v in book.values())))
    print('common',len(common),counts(rows[i]['value'] for i in common))
    print('stops',counts(y['stop']for t in MODELS for y in records(t)))
    write(R/'conclusion.json',dict(phase=4789,offline=True,prior=4788,modelOrder=list(MODELS),trajectories=3*3056,
       sharedFresh=common,mainPass={k:v['contrasts']['fresh']['consistent']for k,v in book.items()},
       limitations=['An observed loss of the initial category can be a valid subtype, alternative wording or incomplete generation.',
           'Polysense pairing uses a limited head-word lexicon. Context words are inseparable from natural scene cues.',
           'The direction readout omits the last three blocks and RMS denominator. Only the groups were ablated.'],models=book))
