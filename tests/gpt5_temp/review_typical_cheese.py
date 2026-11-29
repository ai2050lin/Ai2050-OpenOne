"""Identity adjudication on the sealed external sources, prior to any Qwen case scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from typical_photo_conflict import OUT,read,save,lines

if __name__=='__main__':
    seal=read(OUT/'material-seal.json')
    hits=[(r['name'],p) for r in lines(OUT/'materials.jsonl') for p in r['photos'] if p['conflict']]
    assert [(n,p['sense']) for n,p in hits]==[('cheese','cheese.n.01')]
    name,p=hits[0]
    assert p['exact_lemma'] and not p['parent']
    save(OUT/'scope-review.json',dict(material_sha=seal['sha'],scope='External-only operator review before scoring. All eligible and ineligible stable conflicts logged.',
        reviews=[dict(name=name,offset=p['offset'],admitted=False,reason='食用奶酪的词义一致。图片与人类调查都未限定品种、外皮或切面、整块或熟食配料；同一状态未获核验。WordNet 中该义项另有多个直接上位类，不能计入唯一家族。')],
        sensitivity_note='sugar 的同义词扩展在俚语钱财义上找到绿色，和调查中的食糖所指不同；食糖本义留出仅有两图。'))
