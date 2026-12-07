"""Record the interrupted immutable source run before repeating the material checks."""
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
import palm_unmatched_sources as p

out=p.OUT
assert p.RUN=='palm-unmatched-source-cells-v1'
cli,center=p.Client(p.CENTER,token_file=p.TOKEN_FILE),p.Center(p.CENTER,p.TOKEN_FILE)
p.assert_closed(center)
script=Path(p.__file__);assert p.file_sha(script)==p.read(out/'protocol.json')['analysis']['code_sha256']
url=p.SOURCES[4][1]
r=p.palms.get(url);assert r.status_code==200 and not r.content.startswith(b'%PDF') and 'text/html' in r.headers['Content-Type']
p.write_questions(out/'case_results.jsonl',[dict(key='contrary_windmill',url=url,final=r.url,http=r.status_code,
    content_type=r.headers['Content-Type'],sha256=p.hashlib.sha256(r.content).hexdigest(),error='PDF URL redirected to HTML homepage')])
p.save(out/'conclusion.json',dict(status='failed',phase='read source',exception='pypdf.errors.PdfStreamError: Stream has ended unexpectedly',
    new_pairs_verified=None,scientific_assessment='unscored'))
shutil.copyfile(p.prior.OUT/'questions.jsonl',out/'questions.jsonl');shutil.copyfile(script,out/script.name)
(out/'runtime.log').write_text('Interrupted during PDF extraction. Rechecked HTTP 200 and HTML homepage at the final URL; no scores produced.\n',encoding='utf8')
roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
       'runtime.log':'log',script.name:'script','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility'}
p.save(out/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
rec=cli.submit(p.RUN,out/'archive-files.json','failed','大学旧 PDF 地址重定向至 HTML 主页，保留技术失败与缺件。')
p.readback(center,out,p.RUN,rec)
print(rec['receipt_sha256'],flush=True)
