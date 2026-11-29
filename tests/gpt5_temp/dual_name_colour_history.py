"""Check the authenticated archive for a four-name identity contrast before measuring it."""
from pathlib import Path
from urllib.parse import urlencode
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fresh_flower_names import D as FLOWER, BIRDS, checked_dir, read, save, Client, file_sha
from within_class_colour import SOURCE

def main(token):
    d=checked_dir(FLOWER.parent/'dual_name_identity_colour_v1',240*2**20,operation='双真名同类异色材料与复核包')
    cl=Client(token_file=token)
    hits=[]
    for key,term in [('method','dual-names-sibling-colour-capacity.v1'),('method','qwen-dual-name-within-class-transfer.v1'),('q','同属异色'),('q','别名'),('q','同类物名'),('q','同一上位词')]:
        data=cl.request('/runs?'+urlencode({key:term,'limit':60}))
        hits.append(dict(key=key,term=term,total=data['total'],items=[{k:r.get(k) for k in ('id','reason','title','state')} for r in data['items']]))
    parents={}
    model=read(FLOWER/'model/closeout.json')
    for k,path,rid,names in [
        ('flowers',FLOWER,read(FLOWER/'closeout.json')['run'],['species.json','panel.json','questions.jsonl.gz','protocol.json']),
        ('prior_qwen',ROOT/model['work'],model['run'],['questions.jsonl','protocol.json']),
        ('historic',BIRDS,read(BIRDS/'closeout.json')['run'],['exposure-files.json']),
        ('photos',SOURCE,read(SOURCE/'conclusion.json')['run'],['photo-instances.tsv.gz','questions.jsonl','protocol.json'])]:
        ack=cl.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
        remote={a['name']:a['sha256'] for a in ack['artifacts']};files={n:file_sha(path/n) for n in names};assert files=={n:remote[n] for n in names}
        parents[k]=dict(run=rid,work=path.relative_to(ROOT).as_posix(),receipt=ack['receipt_sha256'],files=files)
    save(d/'history.json',dict(hits=hits,parents=parents,new_validation='Both members of a fixed-parent, different-colour pair must each have two natural independent names. Cross all four names; exclude all previously used or sealed identities, and count whole independent families in two distinct source domains.'))
    print([(r['term'],r['total']) for r in hits],flush=True)

if __name__=='__main__':main(sys.argv[1])
