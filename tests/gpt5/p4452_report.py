"""Read-only audit and report for P4452. Uses stored coefficients, no new optimizations."""
import p4452_local as local
import p4451_compare as exp
import p4450_guard_local as parent
from p4443_restore import file_sha, read, save, need, check_write
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import argparse
import numpy as np

BASE, D = local.ROOT, local.DEST
OUT = BASE / 'summary.json'
STATUS = BASE / 'status.json'
METHODS = exp.scores.METHODS
E = F(1, 10)


def branch_certificate(x, rows, code, record):
    """Read each multiplier exactly, without the solver's integer lift.
    A*t <= B*epsilon + d*norm applies even with ONLY the listed guard rows.
    """
    with np.load(D / record['proof_file'], allow_pickle=False) as proof:
        alpha, beta = proof['split_clip_alpha'], proof['split_clip_beta']
    target = np.flatnonzero(code == 0)
    blocks = [np.flatnonzero(np.isin(code, group)) for group in [(1, 2), (4, 8)]]
    need([len(target), *map(len, blocks)] == [4, 8, 236] and alpha.shape == (2, 4) and
         beta.shape == (244,) and min(alpha.flat) >= 0 and min(beta) >= 0, 'multiplier layout')
    parts = []
    for a, b, ids in zip(alpha, (beta[:8], beta[8:]), blocks, strict=True):
        t = {int(i): F(float(v)) for i, v in zip(target, a, strict=True) if v}
        p = {int(i): F(float(v)) for i, v in zip(ids, b, strict=True) if v}
        A, B = sum(t.values()), sum(p.values())
        weights = {**t, **{i: -v for i, v in p.items()}}
        residual = [sum(v * F(float(x[i, j])) for i, v in weights.items()) for j in range(x.shape[1])]
        d = max(map(abs, residual))
        need(d > 0 and A > E*B, 'expected nonzero focal bound')
        parts.append(dict(target={rows[i]['case_id']: str(v) for i, v in t.items()},
                          guard={rows[i]['case_id']: str(v) for i, v in p.items()},
                          A=str(A), B=str(B), d=str(d), min_required_norm_bound=str((A-E*B)/d),
                          ceiling_if_given_all_16=str((E*B+16*d)/A),
                          necessary_weighted_extra=str(A-E*B-16*d)))
    U = (16*max(F(z['d']) for z in parts)+E*sum(F(z['B']) for z in parts))/sum(F(z['A']) for z in parts)
    need(U == F(record['methods']['split_clip']['gain']['upper']), 'dual reconstruction')
    return dict(branches=parts, upper=str(U),
                combined_norm_lower_bound=str(sum(F(z['min_required_norm_bound']) for z in parts)))


def method_summary(m):
    return dict(lower=m['gain']['lower'], upper=m['gain']['upper'], status=m['gain']['status'],
                parameters=m['parameters'], nonzero=m['nonzero'], branch_norms=m['branch_norms'],
                negative_excess=m['negative_beyond_limit'], min_signed=str(min(F(g['raw_min']) for g in m['groups'].values())),
                final_abs_peak=m['final_abs_peak'])


def build():
    plan, identity = local.inputs()
    idx = read(D / 'local-index.json')
    need(idx['state'] == 'completed' and idx['files'] == parent.inventory(D), 'result identity')
    need(all(read(D / 'reproducibility.json')[k] == v for k, v in identity.items()), 'source drift')
    need(file_sha(D/'protocol.json') == file_sha(exp.PLAN) and file_sha(D/'preflight.json') == file_sha(local.PF)
         and file_sha(D/'questions.json') == plan['dataset']['content_sha256'], 'source copies')
    cases = list(exp.read_rows(D / 'case_results.jsonl.gz'))
    conclusion = read(D / 'conclusion.json')
    need(len(cases) == 60 and all(conclusion[k] == v for k, v in exp.scores.summary(cases).items()), 'summary')
    groups = []
    focal = {}
    lines = exp.read_rows(D / 'responses.jsonl.gz')
    for args, case in zip(exp.cells(local.ORIGIN, local.SOURCE, plan), cases, strict=True):
        tag, site, name, role, scale, x, rows, code = args[:8]
        need(tag == case['case_id'] and file_sha(D / case['proof_file']) == case['sha256'], 'coefficient identity')
        stats = {m: method_summary(case['methods'][m]) for m in METHODS}
        groups.append(dict(pool=tag, site=site, noun=name, role=role, methods=stats))
        neg = Counter()
        smallest = {}
        for row, c in zip(rows, code, strict=True):
            z = next(lines)
            need((z['pool'], z['row'], z['group']) == (tag, row['case_id'], exp.scores.GROUPS[c]), 'row order')
            for m, info in stats.items():
                raw = z['scores'][m]
                value, final = F(raw['signed_min']), F(raw['final'])
                need(value == min(map(F, raw['branches'])) and final ==
                     (max(0, value) if m != 'raw' else value), 'clip identity')
                if c:
                    need(abs(final) <= E, 'final protected row')
                    neg[m] += int(value < -E)
                    if m not in smallest or value < F(smallest[m]['signed_min']):
                        smallest[m] = dict(row=z['row'], noun=row['noun'], phrase=row['phrase'], **raw)
                else:
                    need(final >= F(info['lower']), 'target bound')
        for m, info in stats.items():
            need(neg[m] == info['negative_excess'] and F(info['min_signed']) == F(smallest[m]['signed_min']), 'negative tally')
        if site == 'b29' and name == 'watermelon':
            focal[tag] = dict(scale=scale, worst=smallest, **branch_certificate(x, rows, code, case))
    need(next(lines, None) is None and len(focal) == 2, 'coverage')
    totals = {}
    for m in METHODS:
        best = max(groups, key=lambda z: F(z['methods'][m]['upper']))
        col = [z['methods'][m] for z in groups]
        totals[m] = dict(counts=dict(Counter(z['status'] for z in col)),
            top=best['pool'], max_upper=best['methods'][m]['upper'], all_candidate_guards=244*len(col),
            all_candidate_negative_excess=sum(z['negative_excess'] for z in col),
            widest_gap=str(max(F(z['upper'])-F(z['lower']) for z in col)))
    paired = Counter()
    for g in groups:
        a, b = (g['methods'][m] for m in METHODS[1:])
        paired['split_higher' if F(b['lower']) > F(a['upper']) else
               'single_higher' if F(a['lower']) > F(b['upper']) else 'overlap'] += 1
    return dict(scope=local.NOTE, started=idx['started'], ended=idx['ended'], verified_rows=len(groups)*248,
                totals=totals, paired=dict(paired), b29=focal, groups=groups,
                interpretation='The support bounds are consequences of the two stored B29 certificates. '
                'Sufficient subsets only. No minimality, additional fit, budget change or independent run.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['save', 'verify'])
    opt = parser.parse_args()
    summary = build()
    if opt.action == 'save':
        need(not OUT.exists() and not STATUS.exists(), 'do not overwrite')
        check_write(BASE, 8*2**20)
        save(OUT, summary)
        paths = [Path(__file__).resolve(), Path(local.__file__).resolve(), local.PF, exp.PLAN, exp.FIXED,
                 local.ORIGIN/'local-index.json', D/'local-index.json', D/'conclusion.json', OUT]
        save(STATUS, dict(run_id=None, centre='skipped by user request', state='completed locally',
             scope=local.NOTE, actual_comparisons=120, reused_baselines=60, rows=summary['verified_rows'],
             independent_review=False, preflight=local.PRE, checksums={
                 f.relative_to(exp.BASE.parents[2]).as_posix():file_sha(f) for f in paths}))
    need(read(OUT) == summary and all(file_sha(exp.BASE.parents[2]/k) == h
             for k,h in read(STATUS)['checksums'].items()), 'report checksum or readback')
    print('Verified', summary['verified_rows'], summary['paired'])
    for m,t in summary['totals'].items():
        print(m, t['counts'], t['top'], float(F(t['max_upper'])), t['all_candidate_negative_excess'],
              'max gap', float(F(t['widest_gap'])))
    for k,z in summary['b29'].items():
        print(k, 'scale', z['scale'], 'total necessary', float(F(z['combined_norm_lower_bound'])))
        for b in z['branches']:
            print('guards', list(b['guard']), {j:float(F(b[j])) for j in
                ('A','B','d','min_required_norm_bound','ceiling_if_given_all_16','necessary_weighted_extra')})


if __name__ == '__main__':
    main()
