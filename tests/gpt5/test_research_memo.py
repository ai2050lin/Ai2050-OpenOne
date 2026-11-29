import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from tests.gpt5_temp import research_memo as journal


class ResearchMemoTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory(dir=journal.ROOT / 'tests/gpt5_temp'))
        self.memo = Path(temp) / 'journal.md'
        self.memo.write_text('## Phase 3317: Crystal [2026-11-27 07:58]\n\n'
                             '<!-- source-phase: glm5/3216 -->\n\n回执 abc。\n', 'utf8')
        self.enterContext(patch.multiple(journal, MEMO=self.memo, LOCK=Path(temp) / 'lock'))

    def test_archived_retry(self):
        before = self.memo.read_bytes()
        journal.append_record('## Phase 3216: Crystal [2026-11-27 08:00]\n\n回执 abc。', 'abc')
        with self.assertRaises(ValueError):
            journal.append_record('## Phase 3216: Crystal [2026-11-27 08:00]\n\n回执 changed。', 'changed')
        self.assertEqual(self.memo.read_bytes(), before)

    def test_concurrent_retries_and_distinct_runs(self):
        def write(n):
            journal.append_record(f'## Phase {n}: Powder [2026-11-27 08:00]\n\n回执 r{n}。', f'r{n}')
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(write, [3217, 3218, 3217, 3218]))
        journal.append_note('补记，同题已核。', '补记，同题已核。')
        before = self.memo.read_bytes()
        journal.append_note('补记，同题已核。', '补记，同题已核。')
        self.assertEqual(self.memo.read_bytes(), before)
        self.assertEqual(journal.HEADING.findall(self.memo.read_text('utf8'))[-1][0], '3319')
        self.assertEqual(self.memo.read_text('utf8').count('<!-- study-key:'), 2)

    def test_appended_subheadings_use_level_three(self):
        before = self.memo.read_bytes()
        journal.append_record('## Phase 3217: Colour [2026-11-27 08:00]\n\n'
                              '# Overview\n## Results\n#### Limitations\n\n'
                              '````markdown\n```\n## Code example\n````\n'
                              '~~~python\n# comment\n~~~\n\n'
                              '### Reproduction\n')
        actual = self.memo.read_text('utf8')
        self.assertTrue(self.memo.read_bytes().startswith(before))
        self.assertIn('## Phase 3318: Colour [2026-11-27 08:00]', actual)
        self.assertIn('### Overview\n### Results\n### Limitations', actual)
        self.assertIn('````markdown\n```\n## Code example\n````', actual)
        self.assertIn('~~~python\n# comment\n~~~\n\n### Reproduction', actual)

    def test_note_retry_with_normalized_heading(self):
        note = '#### Follow-up\n\nSame case checked.'
        journal.append_note(note, '#### Follow-up')
        before = self.memo.read_bytes()
        journal.append_note(note, '#### Follow-up')
        self.assertEqual(self.memo.read_bytes(), before)
        self.assertIn('\n### Follow-up\n', self.memo.read_text('utf8'))
