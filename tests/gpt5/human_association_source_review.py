"""Diagnose the publisher's disagreement and bound the coverage of the frozen plan."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import human_free_association_colour as study

ORIGINAL=study.forward_rows
HUES='black blue brown gray grey green orange pink purple red white yellow'.split()


def inspect():
    study.verify()
    discovery,held=study.question_maps()
    pairs=study.read(study.TRANSFER/'material.json')['pairs']
    names={study.normal(q['noun']) for q in [*discovery.values(),*held.values()]}
    observed=set()
    inconsistent=defaultdict(list)
    vectors=defaultdict(Counter)
    with ZipFile(study.ZIP) as z:
        for sheet in ('AppendixA1','AppendixA2'):
            for row in ORIGINAL(z,sheet):
                cue=study.normal(row['Cues'])
                if cue not in names:continue
                observed.add(cue)
                target=study.normal(row['Targets'])
                N=int(row['Sample Size'])
                n=int(row['# Subjects Producing Target '])
                value=float(row['Forward Strength'])
                if n<2 or abs(n/N-value)>.0006:
                    inconsistent[cue].append(dict(target=target,count=n,denominator=N,printed=value,calculated=n/N))
                if target in HUES:
                    vectors[cue][study.normal(target).replace('grey','gray')]=n

    def count(cues):
        valid=[(a,b) for a,b in pairs if all(study.normal(held[k,'word']['noun']) in cues for k in (a,b))]
        informative=[(a,b) for a,b in valid if vectors[study.normal(held[a,'word']['noun'])]!=vectors[study.normal(held[b,'word']['noun'])]]
        return dict(discovery=sum(study.normal(q['noun']) in cues for (key,arm),q in discovery.items() if arm=='word'),
                    comparison_cues=sum(study.normal(q['noun']) in cues for (key,arm),q in held.items() if arm=='word'),
                    complete=len(valid),different_basic_counts=len(informative),
                    valid=valid,informative=informative)
    broad=count(observed)
    strict=count(observed-set(inconsistent))
    study.save(study.D/'source-audit.json',dict(
        timestamp=datetime.now(timezone.utc).isoformat(),frozen_script=study.file_sha(study.ENTRY),
        repair_script=study.file_sha(Path(__file__)),source=study.SHA,
        initial_attempt='The count-to-forward-strength numerical assertion stopped before any target model score read or material file write.',
        technique='Retain all exact cue matches as an optimistic capacity bound. Mark any inconsistent cue ineligible for verified counts. Does not change the vocabulary, paired materials or minimum thresholds.',
        discrepant_cues=sorted(inconsistent),discrepant_rows=sum(map(len,inconsistent.values())),
        max_absolute_error=max(abs(r['calculated']-r['printed']) for vals in inconsistent.values() for r in vals),
        optimistic= broad, verified=strict, qwen_vocab_read=False))
    study.save(study.D/'local-source-conflicts.json',inconsistent)
    return set(inconsistent)


if __name__=='__main__':
    rejected=inspect()
    study.forward_rows=lambda z,name:(r for r in ORIGINAL(z,name) if study.normal(r['Cues']) not in rejected)
    study.coverage()
    c=study.read(study.D/'coverage.json')
    pre=study.read(study.D/'source-audit.json')
    assert c['pairs_complete']==pre['verified']['complete'] and not c['gate']
    study.save(study.D/'validation.json',dict(mathematically_verified_capacity=c,
                optimistic_capacity=pre['optimistic'],held_model_scores_opened=False,new_model_forwards=0,
                original_freeze=study.file_sha(study.D/'freeze.json'),source_archive=study.SHA,
                word_families=dict(discovery=53,comparison=42)))
    with (study.D/'output.log').open('a',encoding='utf8') as log:
        print(datetime.now(timezone.utc).isoformat(),'Source integrity and exact cue coverage:',c,file=log,flush=True)
