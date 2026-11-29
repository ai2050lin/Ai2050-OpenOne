import shutil
import sys
from pathlib import Path
from close_sibling_capacity import verify
from named_photo_colour import OUT, Client, file_sha, read, save

def archive(token):
    target=OUT/'literal-sense'
    target.mkdir(exist_ok=True)
    reason='已运行和保留全部结果。按字面义项名称联结会漏去同一个 WordNet 义项的合法别名，本次覆盖估计仅作实现诊断。'
    roles={'test.py':'script','protocol.json':'protocol','registration.json':'reproducibility','preflight.json':'reproducibility',
           'history.json':'reproducibility','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'output.log':'log','cases-photos.jsonl':'evidence','named_photo_score.py':'reproducibility','reason.txt':'evidence'}
    for n in roles:
        if n=='reason.txt':(target/n).write_text(reason,encoding='utf8')
        else:
            src=Path(__file__).resolve().parents[1]/'gpt5'/n if n=='named_photo_score.py' else OUT/n
            shutil.copyfile(src,target/n)
    assert file_sha(target/'named_photo_score.py')==read(target/'protocol.json')['analysis']['selection']['code']
    client=Client(token_file=token);rid=read(target/'registration.json')['id']
    save(target/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    ack=client.submit(rid,target/'archive-files.json','completed',reason)
    for a in ack['artifacts']:assert file_sha(target/a['name'])==verify(client,target,a)
    print('Verified literal-sense diagnostic',rid,len(ack['artifacts']),flush=True)

if __name__=='__main__':archive(sys.argv[1])
