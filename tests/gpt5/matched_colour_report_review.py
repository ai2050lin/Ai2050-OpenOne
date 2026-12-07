"""Qualify literal colour mentions in the measured continuation; include audit and evidence in the same archive."""
import shutil
from pathlib import Path
import sys
from matched_colour_first_report import OUT, RUN, SCRIPT, VIEW, CENTER, TOKEN_FILE, Client, Center, assert_closed, colour, lines, read, readback, save


def review():
    rows=lines(OUT/'case_results.jsonl')
    notes=[]
    for r in rows:
        if colour(r['word']) is not None:continue
        raw=r['text']
        first_clause=raw.lstrip(':. ').split('. ')[0].strip()
        flags=[]
        if 'A.' in raw and 'B.' in raw:flags.append('lettered_options')
        elif any(v in first_clause for v in [', or ', ', black,', ', red,', ', green,']):flags.append('list_of_colours')
        if r['word'].strip()=='silver':flags.append('named_colour_outside_palette_at_first_step')
        if any(v in first_clause for v in ('yellow-orange','yellowish-orange','greenish brown','yellowish brown','golden yellow')):
            flags.append('compound_shade')
        if r['first_colour'] and r['colour_step'] and r['prefix'] and any(v in r['prefix'].lower() for v in ('light is ','the light','in a different light')):
            flags.append('palette_hit_after_lighting_context')
        if 'single word' in raw:flags.append('instructions_in_continuation')
        notes.append(dict(case_id=r['case_id'],noun=r['noun'],frame=r['frame'],reference=r['reference'],
             actual_first=r['word'],text=raw,reported_palette=r['first_colour'],literal_outcome=r['outcome'],flags=flags))
    save(OUT/'mention-review.json',dict(rules='Post-hoc literal-text flags on observed prefixes; categories overlap. Do not convert them to a new memory accuracy or infer an unobserved answer.',rows=notes))


def archive():
    outcome=read(OUT/'conclusion.json')
    review()
    assert read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'worker.log':'log','first-report-3d.html':'derived','mention-review.json':'derived','last-position-bf16.npz':'native_field'}
    for name in ['material-freeze.json','browser-check.json','raw-check.json','centre-search.json','preflight.json','registration.json',
                 'worker-status.json','new-traces.json','calibration.json','layers.json']:
        files[name]='reproducibility'
    for source in [SCRIPT,VIEW,Path(__file__),SCRIPT.parents[1]/'gpt5_temp/check_matched_colour_raw.py',
                   SCRIPT.parents[1]/'gpt5_temp/check_matched_colour_first_report.cjs']:
        shutil.copyfile(source,OUT/source.name)
        files[source.name]='script' if source==SCRIPT else 'reproducibility'
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt_file=OUT/'server-receipt.json'
    status='completed' if outcome['technical'] and not outcome['missing'] and not outcome['worker']['code'] else 'interrupted'
    receipt=read(receipt_file) if receipt_file.exists() else cli.submit(RUN,manifest,status,'同题生成步、错色原场与逐层投影已保留，另列选项、多色和光照语境以及窗口缺测。')
    readback(center,OUT,RUN,receipt)
    print(status,len(receipt['artifacts']),receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    (archive if sys.argv[1]=='archive' else review)()
