"""P4539 planning only. Pin historical inputs and published candidate IDs. No model or score reads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import check_write
from tools.power_analysis import check_phase
from tools.provenance import check_provenance, model_revision

BASE = HERE / 'result'
OUT = BASE / 'p4539' / 'proposal.json'
MODEL = ROOT / 'models' / 'hf' / 'Qwen3-14B'
AUDITS = {
    4530: 'b0bc333f55d72dd4cfd70cea3dc3f6ba1f263ef3220899229ece4244de678c67',
    4531: '1db80e4897be35ffba059c1657803d091a12f2fe08181589295c328b183850ac',
    4534: '15c2fad5ccbb9b8af12f30699c86a7c47ef26e0b993e6e3479a445e2897820fe',
    4538: 'f3a242ee6e53b42cd9c28a3c1b6485232824a57b04f5d626a8232f826575e27f',
}
SEED = 4539

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def source(n, stage, name):
    root = BASE / ('p%d' % n)
    loc = root / stage / 'local'
    index = loc / 'index.json'
    require(sha(index) == read(root / 'audit.json')['stages'][stage], stage)
    rec = read(index)
    want = rec['plan'] if name == 'offline_plan.json' else rec['files'][name]
    p = loc.parent / name if name == 'offline_plan.json' else loc / name
    require(rec['state'] == 'completed' and sha(p) == want, str(p))
    return p

def design():
    for n, value in AUDITS.items():
        require(sha(BASE / ('p%d' % n) / 'audit.json') == value, 'audit %d' % n)
    snap = read(source(4530, 'native', 'offline_plan.json'))['snapshot']
    for name in ['config.json', 'tokenizer.json']:
        require(sha(MODEL / name) == snap['hashes'][name], name)
    summary = read(source(4530, 'units', 'conclusion.json'))['summary']
    heads = [[27 + k, h] for k, h in summary['head']]
    units = [[27 + k, h] for k, h in summary['unit'][:3]]
    require(heads == [[28, 6], [30, 5]] and units == [[33, 16918], [31, 13774], [32, 12687]], 'candidates')
    with source(4530, 'units', 'cases.csv').open(encoding='utf-8-sig', newline='') as fp:
        example = [v for v in csv.DictReader(fp) if v['code'] == 'JAMU2' and v['rival'] == 'JAOF' and v['pool'] == 'genusSame']
    require(len(example) == 4 and all(r['discovery'] == 'True' for r in example), 'exposure')
    questions = source(4531, 'material', 'questions.json')
    q = read(questions)
    identifiers = {'JAMU2': [[7176,7177],[7178,7179],[122,123]],
                   'JAOF': [[7180,7181],[7182,7183],[124,125]]}
    slots = ['taxon', 'common', 'historic']
    def validate(i, code, order):
        v = q[i]
        pos = v['pos']
        require(v['code'] == code and pos[-1] == len(v['ids']) - 1 and
                (pos[0] < pos[1]) == (order == 0) and 'flower' in v['text'], 'wrong prompt %d' % i)
    pairs = []
    for a, b in zip(identifiers['JAMU2'], identifiers['JAOF']):
        for order in range(2):
            validate(a[order], 'JAMU2', order)
            validate(b[order], 'JAOF', order)
            pairs.append([a[order], b[order]])
    donors = []
    # Rotate the source register once, holding order fixed. All arms refer to input IDs, never answers.
    for i, code in enumerate(identifiers):
        other = list(identifiers)[1-i]
        for r in range(3):
            for order in range(2):
                donors.append(dict(receiver=identifiers[code][r][order],
                    same_other_name=identifiers[code][(r+1)%3][order],
                    rival_other_name=identifiers[other][(r+1)%3][order],
                    rival_same_register=identifiers[other][r][order]))
    panel = source(4534, 'pairs', 'panel.npz')
    strata = {}
    with np.load(panel, allow_pickle=False) as m:
        V = m['U']
        for scope, total in [('primary',4308),('same',3208)]:
            selected = m['pair'][m['scope_'+scope]]
            subjects = np.unique(selected)
            require(len(selected) == total and not m['dev'][subjects].any(), 'roster')
            for t in subjects:
                ids = V[t]
                code = q[ids[0,0]]['code']
                for (reg, order), pos in np.ndenumerate(ids):
                    validate(pos, code, order)
                    require(m['names'][t,reg] == q[pos]['name'], 'register')
            strata[scope] = dict(species=len(subjects), genera=len(set(m['gen'][subjects])),
                        families=len(set(m['family'][subjects])), pairs=total, memberRows=subjects.tolist())
        # Use one fixed question per species for the paired binary planning endpoint.
        main = V[strata['primary']['memberRows'],0,0].tolist()
        require(len(set(main)) == len({q[i]['code'] for i in main}) == 796, 'deduplication')
    power = [check_phase(.05, n, p_d=p) for n,p in [(12,.10),(796,.10),(796,.20),(107,.10)]]
    return dict(phase=4539, status='planning_only', run_id=None, center_receipt=None,
        scope='Exposed Qwen3-14B BF16 English flower-only material. No new scores, no blind claims, no parameter changes.',
        parents={str(k):v for k,v in AUDITS.items()}, snapshot=snap, seed=SEED,
        program=sha(Path(__file__)), power_tool=sha(ROOT/'tools/power_analysis.py'),
        inputs=dict(questions='p4531/material/local/questions.json', questions_sha256=sha(questions),
            panel='p4534/pairs/local/panel.npz', panel_sha256=sha(panel),
            indices='zero-based P4531 question rows. P4534 U axes species, register, order. Use IDs for matching only.',
            exposure='Jasmine and broad panel previously seen. No lockbox inputs. Overlapping cohorts never pooled.',
            jasmine=identifiers, registers=slots, orders=['NP2','PN4'], matched=pairs, donors=donors,
            strata=strata, primary_question_ids=main),
        proposal=dict(heads=heads, products=units, late_control=[34,9998], position='last nonpadding prompt token',
            primary='H: joint B28/H6 and B30/H5 pre-O ablation vs baseline. One taxon NP2 per primary member. Paired drop in unique top-11 group match to historical reference. A score diagnostic, not free text or knowledge.',
            component='Ablate each head, each product and all three products separately. Products before down projection. Recompute all downstream operations. No target ID affects an intervention.',
            mediation='While H remains blocked, clamp the three later products to pre-recorded clean recipient, same-species alternate name or same-color rival with aligned register and order. Include all donor arms on intact heads. Clamp B34/9998 separately as downstream control.',
            diagnostic='Jasmine profiles illustrate implementation and counterexamples only. Also collect matched-order contrast in the broad primary and same strata. No inference from six matched prompts.',
            controls=['exact clean replay and native reinsertion', 'random matched layer and cardinality',
                      'residual write dose matched and wrong direction', 'intact donor clamps', 'other genus same color and same genus other color when available'],
            stop=['snapshot/tokenization or replay mismatch','unmatched dose or missing control for corresponding claim',
                  'unresolved memory, route, power, or resource check','no post-hoc threshold or dose search'],
            execution='Draft only. Before GPU pin complete token groups, candidate/control indices, measured family power, run budget, model shards and tested hook code. One local CUDA model at a time.'),
        nominal=dict(delta=.05, alpha=.05, target_power=.80, rows=power,
            caution='Unclustered binary heuristic only. Repeated questions and same family are not independent. Not a power calculation for difference-in-differences.'),
        ready_for_gpu=False)

def git(*args):
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),*args],cwd=ROOT).strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['create','verify'])
    args = parser.parse_args()
    check_write(OUT,4*2**20,operation='P4539 protocol')
    value = design()
    if args.mode == 'create':
        prov = dict(git_sha=git('rev-parse','HEAD').decode(),git_dirty=bool(git('status','--porcelain')),
                    model_path=str(MODEL),model_revision=model_revision(MODEL),seed=SEED)
        doc = dict(provenance=prov,plan=value)
        require(not check_provenance(doc), 'metadata')
        OUT.parent.mkdir(parents=True,exist_ok=True)
        with OUT.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(doc,f,ensure_ascii=False,sort_keys=True,indent=1)
            f.write('\n')
    stored = read(OUT)
    require(not check_provenance(stored) and stored['plan']==value,'plan differs')
    print('Verified planning inputs, no execution.',sha(OUT),len(value['inputs']['primary_question_ids']))

if __name__ == '__main__':
    main()
