## Phase 3600: GitHub 代码发布与私有研究产物隔离 [2026-11-29 07:21]

原待推提交 `f5c64853c` 新增了 6,276 个研究结果文件，其中含封存题目、评分材料及私有回执。另有 45 个自动临时目录内的 198 个文件、8 个依赖或运行副本。以上文件均留在本机。完整快照可由本地引用 `refs/local-backups/main-before-github-20261129` 恢复。后续新结果默认走研究归档，Git 继续跟踪原有的 84 个结果文件。

原诊断的 1,974.9 MiB 是未推送 blob 在本机对象库中的占用之和。历史传输错误缺少原始日志，无法判定中断点。整理后相对远端基线用 `git pack-objects --thin --delta-base-offset --revs --stdout` 测得 6,426,355 字节（6.13 MiB）。普通快进推送成功，`git ls-remote origin refs/heads/main` 独立读回发布提交 `f7f66da20befbd156a4edf36b5796dc6cfdc3557`，父提交为 `489d2ec2a`。

本机 pre-push 钩子在 PATH 缺少 git-lfs 时使用已安装的 Git LFS。用精简 PATH 和空引用输入验证，钩子调用了原有 LFS 检查并正常退出。此次工作只核对 Git 发布链路，未运行模型或新增机制证据。
