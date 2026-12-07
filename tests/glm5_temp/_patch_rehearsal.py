import io
P = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\unaided_colour_layer_sparsity.py'
s = io.open(P, encoding='utf-8').read()

def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)

# device bug in record-mode fork control branch
rep("spawn(g+'_ctrl',(yout[b].float()+rotate(out[:n,-1].float()-yout[b].float())).to(yout[b].dtype),None,b+1)",
    "spawn(g+'_ctrl',(yout[b].float()+rotate(out[:n,-1].cuda().float()-yout[b].float())).to(yout[b].dtype),None,b+1)")
# rehearsal mode
rep("from time import monotonic\n", "from time import monotonic,monotonic_ns\n")
rep("SYNTHETIC=REPO/'tests/glm5_temp/unaided_layer_sparsity_selftest'",
    "SYNTHETIC=REPO/'tests/glm5_temp/unaided_layer_sparsity_selftest'\nREH=REPO/'tests/gpt5_temp/unaided_colour_layer_sparsity_rehearsal'")
rep("def acquire(smoke):", "def acquire(smoke,rehearsal=False):")
rep("    dest=SMOKE if smoke else Path(os.environ['AI2050_TEST_WORK_DIR'])\n    if smoke:",
    "    dest=SMOKE if smoke else (REH if rehearsal else Path(os.environ['AI2050_TEST_WORK_DIR']))\n    if smoke or rehearsal:")
rep("    if smoke:\n        packs=[packs[i] for i in SMOKE_PACKETS]", "    if smoke or rehearsal:\n        packs=[packs[i] for i in SMOKE_PACKETS]")
rep("smoke={smoke}; {CAP}s budget", "smoke={smoke or rehearsal}; {CAP}s budget")
rep("out=run_packet(model,packet,spec,choices,not smoke,smoke or index==len(packs)-1,",
    "out=run_packet(model,packet,spec,choices,not (smoke or rehearsal),(smoke or rehearsal) or index==len(packs)-1,")
rep("worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv)",
    "worker() if sys.argv[1]=='worker' else acquire('--smoke' in sys.argv,'--rehearsal' in sys.argv)")
rep("'selftest':selftest,'report':report}[sys.argv[1]]())",
    "'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())")
rep("def smoke():", '''def rehearsal():
    """Record-mode path on the four smoke packets: every arm, control branch, incremental save and the analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','layer-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire','--rehearsal'],timeout=1800,check=True)
    spec=provisional_spec();qs=[q for i in SMOKE_PACKETS for q in packets(lines(FIXED/'questions.jsonl'))[i]['rows']]
    conclusion=analyse(REH,spec,qs)
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        groups=sorted(conclusion['groups']),layer_profile_lines=len((REH/'layer-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)
    return 0


def smoke():''')
rep("    assert sum(st['group_archive_eligible'].values())>0 and st['group_archive_exact']==st['group_archive_eligible'],'fork did not reproduce archived group arms'",
    "    assert sum(st['group_archive_eligible'].values())>0 and st['group_archive_exact']==st['group_archive_eligible'],'fork did not reproduce archived group arms'\n"
    "    rh=read(REH/'rehearsal.json')\n"
    "    assert rh['script_sha256']==file_sha(SCRIPT) and rh['arms']==len(arm_names(spec)) and (REH/'layer-profile.md').exists(),'record-mode rehearsal must precede the formal run'")
io.open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched')
