"""Offline row lookup, indices are original panel rows, not the sorted subset index."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
def lookup(row,key='B31/U4790'):
    db=json.loads((ROOT/'research/gpt5/native_atlas/p4767/llama.json').read_text('utf8'))
    with (ROOT/db['evidence']['root']/'case_results.jsonl').open(encoding='utf8')as f:
        r=next(json.loads(s)for s in f if json.loads(s)['row']==row)
    return dict(run=db['run'],unit=db['nodes'][key],arms=db['legend'],case=r)
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),*sys.argv[2:]),ensure_ascii=False,indent=1))
