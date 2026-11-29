"""Finish interrupted manifest assembly on saved native outputs; verify all prior scientific products remain identical."""
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from unaided_pear_alias import OUT,read,save,file_sha
from unaided_pear_score import score

w=Path(read(OUT/'work.json')['work'])
frozen=w/'frozen-unaided_pear_score.py'
dep='tests/gpt5/unaided_pear_score.py';expected=read(w/'protocol.json')['analysis']['selection']['dependencies'][dep]
assert file_sha(frozen)==expected
assert (ROOT/dep).read_text('utf8').replace('from pathlib import Path\n','',1)==frozen.read_text('utf8')
if not (w/'initial-receipt.json').exists():shutil.copyfile(w/'server-receipt.json',w/'initial-receipt.json')
products=['case_results.jsonl','conclusion.json','validation.json','native-answers.jsonl',*read(w/'native.json')['files']]
before={n:file_sha(w/n) for n in products}
score(w)
assert before=={n:file_sha(w/n) for n in products}
shutil.copyfile(w/'unaided_pear_score.py',w/'repaired-unaided_pear_score.py')
shutil.copyfile(frozen,w/'unaided_pear_score.py')
save(w/'scoring-recovery.json',dict(reason='Initial post-scoring artifact manifest lacked pathlib.Path import. Rebuilt on CPU from previously saved native tensors; no extra GPU call.',frozen=expected,repaired=file_sha(ROOT/dep),unchanged=before))
print('Verified original frozen and repaired scorer, and unchanged results and raw fields.')
