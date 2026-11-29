"""Reconcile RDF term labels that repeat their own URI, leaving the frozen word join intact."""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import json
import eat_association_colour as study


def literal(text):
    value=json.loads(text)
    if isinstance(value,str) and value.startswith('http://www.eat.rl.ac.uk/#term='):
        return study.term(value)
    return value


def main():
    previous=study.read(study.D/'capacity.json')
    assert previous['held_logits_read'] is False and previous['fit_count']==previous['eval_count']==0
    local=study.read(study.D/'local-counts.json')
    identity_failures=[v for v in local.values() if v.get('issues',{}).get('term label disagrees with graph cue')]
    assert len(identity_failures)==60 and all('term label disagrees with graph cue' in v['issues'] and len(v['issues'])==1 for v in identity_failures)
    study.save(study.D/'source-parser-amendment.json',dict(timestamp=datetime.now(timezone.utc).isoformat(),
         entry_sha=study.file_sha(study.ENTRY),shim_sha=study.file_sha(Path(__file__)),
         source=study.SHA,original_capacity=previous,
         reason='The archive rdfs:label repeats a term URI as a literal. Only this label format is decoded as a URI, so the explicit cue and response, casing rule, counts, common denominator and threshold retain the original meaning. No rerun of model computation or held score reading.'))
    study.json=SimpleNamespace(loads=literal)
    study.coverage()


if __name__=='__main__':
    main()
