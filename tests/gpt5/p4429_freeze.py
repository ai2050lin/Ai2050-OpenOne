"""Freeze per-model candidates only after the model's own pilot receipt."""
from p4429_material import freeze,read,OUT,ROOT,file_sha,save,digest
import sys
def choose(folder,tag,mode):
    w=OUT.parent/'routine-work'/folder
    receipt=read(w/'server-receipt.json')
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    result=read(w/'conclusion.json')
    assert result['mode']=='pilot' and result['metrics']['frame1']['paired_rate']>=.8
    assert next(f for f in receipt['artifacts'] if f['name']=='conclusion.json')['sha256']==file_sha(w/'conclusion.json')
    candidate=result['candidate']
    select=dict(candidate=candidate,run_id=receipt['run_id'],arm='write4',source='part 2 cue, fixed before either question, one destination shared by both suffixes',
          restriction='Only frame 1 passed on every model. Picks use the entire exploratory pilot; not independent mechanism evidence on pilot.',
          gates='32 held entities, 2 color pairs, both mappings and orders. 3000 entity bootstrap, seed 4429. Joint advantage over best symmetric bias 1/2/4/6/8/10/12/16/20/24/32 and both/wrong/random writes, conditional on both initially correct, CI lower>0 AND protection loss CI upper<=.05. Require at least .8 double baseline and pass confirm and lock separately. Head minus matched control margin-loss lower bound>0 on both. Unit and scalar exploratory. Scores in 4 colors. No tuning.',
          forward='readout SDPA; query-selected head from pilot. Correction to one use of a GQA value via W_O.T (new colour vs mean unembedding incl norm gain), size 4x source V norm. Secondary 1x. No learned selector or injection conditional on eventual query.')
    name=result['model']
    save(OUT/(tag+'.selection.json'),select)
    freeze(name,mode,tag,select)
if __name__=='__main__':choose(*sys.argv[1:])
