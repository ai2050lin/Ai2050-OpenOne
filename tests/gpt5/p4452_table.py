"""Export the 60 paired P4452 cases. Numeric columns are previews only."""
import csv
import io
from fractions import Fraction as F
from p4443_restore import BASE, read, file_sha, check_write, need

HERE = BASE / 'p4452'
PATH = HERE / 'comparison.csv'


def table():
    summary = HERE / 'summary.json'
    need(file_sha(summary) == read(HERE/'status.json')['checksums']['tests/gpt5/result/p4452/summary.json'],
         'summary drift')
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    methods = ('raw', 'single_clip', 'split_clip')
    fields = ('status', 'lower_preview', 'upper_preview', 'parameters', 'nonzero', 'norm1', 'norm2',
              'guards_below_minus_0.1_before_clip', 'signed_min', 'guard_abs_peak_after')
    writer.writerow(['case_id', 'site', 'noun', 'part', 'targets', 'guards',
                     *(m+'_'+f for m in methods for f in fields)])
    for case in read(summary)['groups']:
        row = [case['pool'], case['site'], case['noun'], ('skin', 'flesh')[case['role']], 4, 244]
        for m in methods:
            s = case['methods'][m]
            norms = [float(F(x)) for x in s['branch_norms']]
            row.extend([s['status'], float(F(s['lower'])), float(F(s['upper'])), s['parameters'],
                        s['nonzero'], norms[0], norms[1] if len(norms)==2 else '', s['negative_excess'],
                        float(F(s['min_signed'])), float(F(s['final_abs_peak']))])
        writer.writerow(row)
    return out.getvalue().encode('utf-8-sig')


if __name__ == '__main__':
    content = table()
    if not PATH.exists():
        check_write(HERE, 2**20)
        with PATH.open('xb') as f:
            f.write(content)
    need(PATH.read_bytes() == content, 'table drift')
    with PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    need(len(rows)==len({r['case_id'] for r in rows})==60 and all(len(r)==36 for r in rows), 'coverage')
    print(len(rows), file_sha(PATH))
