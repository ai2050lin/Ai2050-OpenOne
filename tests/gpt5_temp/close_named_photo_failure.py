import shutil
import sys
from pathlib import Path
from close_sibling_capacity import verify
from named_photo_colour import OUT, Client, read, save, file_sha

def close(token):
    dst=OUT/'startup-failure'
    dst.mkdir(exist_ok=True)
    roles={'protocol.json':'protocol','questions.jsonl':'questions','registration.json':'reproducibility','preflight.json':'reproducibility',
           'test.py':'script','named_photo_score.py':'reproducibility','output.log':'log','conclusion.json':'results'}
    for name in ('protocol.json','questions.jsonl','registration.json','preflight.json','test.py'):
        shutil.copyfile(OUT/name,dst/name)
    scorer=Path(__file__).resolve().parents[1]/'gpt5/named_photo_score.py'
    assert file_sha(scorer)==read(dst/'protocol.json')['analysis']['selection']['code']
    shutil.copyfile(scorer,dst/scorer.name)
    msg="named_photo_score.py line 37: file_sha(__file__) called Path.open on a str. AttributeError: 'str' object has no attribute 'open'. Exit code 1. No data scored."
    (dst/'output.log').write_text(msg+'\n',encoding='utf8')
    save(dst/'conclusion.json',dict(state='failed',reason=msg,scored_rows=0))
    save(dst/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    c=Client(token_file=token)
    rid=read(dst/'registration.json')['id']
    ack=c.submit(rid,dst/'archive-files.json','failed',msg)
    assert ack['readback_verified']
    for a in ack['artifacts']:
        assert verify(c,dst,a)==file_sha(dst/a['name'])
    print('Verified failed technical start',rid,len(ack['artifacts']))

if __name__=='__main__':close(sys.argv[1])
