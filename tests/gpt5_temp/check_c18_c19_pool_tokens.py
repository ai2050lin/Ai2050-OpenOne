"""Temp check: verify scoring-pool tokenization for C18a (bilingual objects) and
C19a (colour pool) in the Qwen3-4B tokenizer. No GPU. Deletes nothing."""
import json
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
TOK = REPO/'models/hf/qwen3-4b/tokenizer.json'
assert TOK.is_file(), TOK
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(TOK))
vocab = tok.get_vocab()

def ids_for(word):
    """All single vocab keys equal to the word (with optional space prefix stripped)."""
    out = sorted(v for k, v in vocab.items() if k.lstrip('Ġ▁ ') == word)
    return out

def enc(s):
    return tok.encode(s).ids

PAIRS = [('apple', '苹果'), ('banana', '香蕉'), ('grape', '葡萄'), ('lemon', '柠檬'),
         ('tiger', '老虎'), ('rabbit', '兔子'), ('panda', '熊猫'), ('eagle', '老鹰'),
         ('river', '河流'), ('garden', '花园'), ('basket', '篮子'), ('candle', '蜡烛'),
         ('bridge', '桥'), ('planet', '行星'), ('castle', '城堡'), ('pepper', '辣椒'),
         ('sailor', '水手'), ('pilot', '飞行员'), ('lawyer', '律师'), ('singer', '歌手'),
         ('temple', '寺庙'), ('harbor', '港口'), ('meadow', '草地'), ('compass', '指南针'),
         ('hammer', '锤子'), ('ladder', '梯子'), ('anchor', '锚'), ('violin', '小提琴'),
         (' kettle', None)]
report = {'pairs': {}, 'colours': {}, 'frames': {}}
for en, zh in PAIRS[:28]:
    if zh is None:
        continue
    report['pairs'][f'{en}/{zh}'] = dict(en_ids=ids_for(en), zh_ids=ids_for(zh),
        en_enc=enc(' '+en), zh_enc=enc(zh), en_len=len(enc(' '+en)), zh_len=len(enc(zh)))
COLOURS = ['red', 'blue', 'green', 'yellow', 'black', 'white']
for c in COLOURS:
    report['colours'][c] = dict(ids=ids_for(c), enc=enc(' '+c), len=len(enc(' '+c)))
FRAMES = ['把下面的句子翻译成英文：苹果在桌子上。\nEnglish: The ___',
          'Translate the sentence into Chinese:\nThe apple is on the table.\n中文：___',
          'The apple is red. The banana is yellow. Question: What colour is the apple? Answer: ___',
          'The apple has a red colour. The banana has a yellow colour. Question: The colour of the apple is ___']
for f in FRAMES:
    ids = enc(f)
    report['frames'][f[:24]] = dict(n=len(ids), decoded_ok=bool(tok.decode(ids) == f))
print(json.dumps(report, ensure_ascii=False, indent=1))
