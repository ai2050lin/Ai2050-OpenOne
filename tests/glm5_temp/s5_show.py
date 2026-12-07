"""Print the compact parts of the independent verification report."""
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding='utf-8'))
out = []
for k in ('source_run_id', 'source_receipt_sha256', 'model_snapshot', 'families', 'elapsed_seconds'):
    out.append('%s=%s' % (k, d.get(k)))
out.append('by_frame=' + json.dumps(d['by_frame'], ensure_ascii=False, indent=1))
out.append('by_frame_instruction=' + json.dumps(d['by_frame_instruction'], ensure_ascii=False, indent=1))
out.append('method_scores=' + json.dumps(d['method_scores'], ensure_ascii=False, indent=1))
out.append('three_explanations=' + json.dumps(d['three_explanations'], ensure_ascii=False, indent=1))
out.append('comparison matched=%s/%s' % (d['comparison_with_frozen_scores']['matched'], d['comparison_with_frozen_scores']['total']))
out.append('colour_attractor=' + json.dumps(d.get('colour_attractor'), ensure_ascii=False, indent=1))
out.append('confound_checks=' + json.dumps(d.get('confound_checks'), ensure_ascii=False, indent=1))
for f, e in d['three_explanations'].items():
    for k in ('off_answers_backup_by_current_and_backup', 'off_answers_backup_by_current_colour', 'on_answers_current_by_current_colour', 'switch_rate_by_current_colour'):
        out.append('%s %s=%s' % (f, k, json.dumps(e.get(k), ensure_ascii=False)))
print('\n'.join(out))
