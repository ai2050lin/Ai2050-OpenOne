"""Bind the native question index first, as required by the centre's same-question resolver."""
import shutil
from pathlib import Path
from unittest.mock import patch

from deploy import fleet_evidence
import no_report_writer_replay as replay
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,file_sha,read,readback,save,write_questions
from white_source_shape_field_preflight import lines


def verify(receipt,source):
    folder=replay.OUT
    class LocalStore:
        def download(self,sha):
            item=next(a for a in receipt['artifacts'] if a['sha256']==sha)
            return folder/item['name']
        def get(self,run):
            assert run==receipt['run_id']
            return dict(plan=read(folder/'protocol.json'))
    index={row['case_id']:row for row in lines(source/'case_results.jsonl')}
    raw_views=[]
    with patch.object(fleet_evidence,'archive',return_value=LocalStore()):
        for name in sorted(folder.glob('case-replay-*.json')):
            cid=read(name)['case_id']
            case=fleet_evidence.case(receipt,cid)
            data=fleet_evidence.replay(receipt,case,name.name)
            assert data['token_ids']==index[cid]['input_ids'] and data['prompt']==index[cid]['prompt']
            assert case['observed']==index[cid]['observed'] and len(data['points'])==24
            raw_views.append(cid)
    assert len(raw_views)==4
    save(folder/'centre-replay-check.json',dict(cases=raw_views,total_indexed=len(index),native_points=96,
         verified_with='Production case and replay code, using local hash-checked signed-receipt objects.',receipt=receipt['receipt_sha256']))


def main():
    cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(c)
    folder=replay.OUT
    run=replay.study.RUN
    loc=read(replay.study.crossover.OUT/'run-location.json')
    source=Path(read(Path(loc['record'])/'review.json')['scratch'])
    parent=read(Path(loc['record'])/'server-receipt.json')
    hashes={a['name']:a['sha256'] for a in parent['artifacts']}
    assert file_sha(source/'case_results.jsonl')==hashes['case_results.jsonl']
    receipt=cli.request('/runs/'+run+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==read(folder/'server-receipt.json')['receipt_sha256']
    name='native-case-index.jsonl'
    newscript=Path(__file__).name
    if receipt['artifacts'][0]['name']!=name:
        qs=lines(source/'case_results.jsonl')
        assert len(qs)==len({q['case_id'] for q in qs})==192
        write_questions(folder/name,[{k:q[k] for k in ('case_id','family','frame','noun','variant','prompt','input_ids','observed','sites','file','row')}|
                                    dict(source_run=loc['run_id'],source_receipt=parent['receipt_sha256']) for q in qs])
        shutil.copyfile(Path(__file__),folder/newscript)
        manifest=read(folder/'replay-manifest.json')
        manifest['files']=[dict(path=name,role='case_results',retention='core'),*manifest['files'],dict(path=newscript,role='script',retention='core')]
        save(folder/'centre-replay-manifest.json',manifest)
        original=receipt
        receipt=cli.submit(run,folder/'centre-replay-manifest.json','completed','追加含实测首词的 192 题索引，供中心同题回放解析。',
                           parent_manifest_sha=receipt['manifest_sha256'])
        assert all(a in receipt['artifacts'] for a in original['artifacts'])
    verify(receipt,source)
    readback(c,folder,run,receipt)
    print('Verified 4 centre-format native replays and',len(receipt['artifacts']),'objects.',flush=True)


if __name__=='__main__':main()
