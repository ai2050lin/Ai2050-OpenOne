"""Isolated engineering fixtures for tools/memo_phase.py（研究记录取号入口）.

全部写入临时目录；不触碰真实 MEMO、真实预留账本和真实锁文件。
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location('memo_phase_tool', ROOT / 'tools/memo_phase.py')
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


class MemoPhaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.base = Path(self.tmp.name)
        self.live = {k: k + '.md' for k in tool.LIVE}          # 相对 ROOT 的路径，与真实 LIVE 同构
        self.paths = {k: self.base / v for k, v in self.live.items()}
        self.alloc = self.base / 'alloc.jsonl'
        self.lock = self.base / 'alloc.lock'
        self.patches = [patch.object(tool, 'LIVE', self.live), patch.object(tool, 'ALLOC', self.alloc),
                        patch.object(tool, 'LOCK', self.lock), patch.object(tool, 'ROOT', self.base)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        try:
            self.tmp.cleanup()
        except (SystemExit, OSError):
            pass   # 有些运行环境会拦截批量删除；目录在系统临时目录里，不影响任何记录

    def run_tool(self, *argv):
        out = io.StringIO()
        with patch.object(sys, 'argv', ['memo_phase.py', *argv]), contextlib.redirect_stdout(out):
            code = tool.main()
        return code, json.loads(out.getvalue())

    def seed(self, headings):
        for key, lines in headings.items():
            self.paths[key].write_text('# 记录\n\n' + ''.join(lines), encoding='utf-8')

    def test_next_takes_max_over_all_files_and_reservations(self):
        self.seed({'glm5': ['## Phase 10: 甲 [2026-11-01 00:00]\n\n正文\n'],
                   'gpt5': ['## Phase 12: 乙 [2026-11-01 00:00]\n'],
                   'glm5mirror': ['## Phase 11: 丙 [2026-11-01 00:00]\n']})
        self.alloc.write_text(json.dumps({'phase': 13, 'title': '丁'}) + '\n', encoding='utf-8')
        code, rec = self.run_tool('next', '--title', '戊', '--target', 'gpt5', '--note', '夹具')
        self.assertEqual((code, rec['phase']), (0, 14))
        rows = [json.loads(line) for line in self.alloc.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['phase'] for r in rows], [13, 14])   # 预留账本只追加

    def test_append_writes_body_once_and_index_lines_elsewhere(self):
        body = self.base / 'body.md'
        body.write_text('### 小节\n\n第 {N} 条，时间 {TS}。\n- 一\n- 二\n', encoding='utf-8')
        self.run_tool('next', '--title', '测试标题', '--target', 'gpt5')
        code, out = self.run_tool('append', '--phase', '1', '--body', str(body), '--target', 'gpt5')
        self.assertEqual(code, 0)
        self.assertTrue(out['disk_readback_ok'])
        text = self.paths['gpt5'].read_text(encoding='utf-8')
        self.assertTrue(text.startswith('\n## Phase 1: 测试标题 ['))
        self.assertTrue(text.endswith('\n- 一\n- 二\n'))
        self.assertIn('第 1 条，时间 20', text)   # 占位符已替换
        self.assertEqual(text.count('## Phase 1:'), 1)
        for key in ('glm5', 'glm5mirror'):
            stub = self.paths[key].read_text(encoding='utf-8')
            self.assertEqual(stub.count('## Phase 1:'), 1)
            self.assertIn('（索引）正文在 `gpt5.md` 同号条目。', stub)
        size = {k: p.stat().st_size for k, p in self.paths.items()}
        with self.assertRaises(SystemExit):
            self.run_tool('append', '--phase', '1', '--body', str(body), '--target', 'gpt5')
        self.assertEqual({k: p.stat().st_size for k, p in self.paths.items()}, size)   # 撞号时一个字节都不写
        self.assertTrue(self.lock.exists())   # 锁文件常驻，不靠删除释放

    def test_check_reports_same_number_with_different_content(self):
        self.seed({'glm5': ['## Phase 7: 甲 [2026-11-01 00:00]\n'],
                   'gpt5': ['## Phase 7: 乙 [2026-11-01 00:00]\n'],
                   'glm5mirror': ['## Phase 7: 乙 [2026-11-01 00:00]\n']})
        code, out = self.run_tool('check')
        self.assertEqual(code, 0)
        self.assertEqual(sorted(out['collisions_same_number_different_content']), ['7'])
        self.assertEqual([c['files'] for c in out['collisions_same_number_different_content']['7']],
                         [[self.paths['glm5'].as_posix()],
                          sorted([self.paths['gpt5'].as_posix(), self.paths['glm5mirror'].as_posix()])])
        self.assertEqual(out['same_entry_mirrored_in_two_files'], {})   # 撞号的号不再算作镜像
        _, out = self.run_tool('next', '--title', '丙')
        self.assertEqual(out['phase'], 8)

    def test_append_keeps_bom_and_existing_bytes(self):
        target = self.paths['gpt5']
        original = b'\xef\xbb\xbf' + '# 记录\n\n## Phase 2: 旧记录 [2026-11-01 00:00]\n\n旧正文\n'.encode('utf-8')
        target.write_bytes(original)
        data = '\n## Phase 3: 新记录 [2026-11-01 00:00]\n\n新正文\n'.encode('utf-8')
        tool._append_bytes(target, data)
        self.assertEqual(target.read_bytes(), original + b'\n' + data)   # 只追加；旧文末只有一个换行时补一个空行，开头的 BOM 与旧内容原样保留

    def test_sub_number_is_not_a_collision(self):
        self.seed({'glm5': ['## Phase 9: 甲 [2026-11-01 00:00]\n', '## Phase 9-1: 甲补记 [2026-11-01 00:00]\n']})
        _, out = self.run_tool('check')
        self.assertEqual(out['collisions_same_number_different_content'], {})


if __name__ == '__main__':
    unittest.main()
