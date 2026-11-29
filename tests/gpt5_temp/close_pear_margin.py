from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_pear_margin import OUT,ROOT,WHY,read,lines,file_sha
from build_object_colour_index import lookup

if sys.argv[1]=='archive':
    b=read(OUT/'browser.json');assert b['cases']==43 and b['verifiedScores']==26 and b['aggregate']==12 and b['nativeToken'] and b['empty'] and not b['errors']
    roles=common_roles()
    for n in ('frozen-comparisons.json','contrasts.json','public-screen.jsonl','material-followup.json'):roles[n]='evidence'
    shutil.copyfile(Path(__file__),OUT/'close_pear_margin.py');roles['close_pear_margin.py']='reproducibility'
    publish(OUT,WHY,roles,['unaided_pear_margin.py','unaided_pear_margin_score.py','unaided_pear_margin_review.py','unaided_pear_margin_view.js',
                          'test_pear_margin_replay.cjs','build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    for name in ("Williams' Bon Chretien","Beurre d'Apremont",'Calebasse Bosc'):
        result=StringIO()
        with redirect_stdout(result):lookup(name)
        hits=[json.loads(line) for line in result.getvalue().splitlines() if '无档案梨品种首步棕色分数' in line]
        assert len({h['case'] for h in hits})==4 and all(Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(OUT,OUT,3211,'Bosc 名称是否提高最终未选中的棕色得分以及独立正例筛查',PAGE)
    print('Verified shared replay, name retrieval, readback hashes and journals.')
