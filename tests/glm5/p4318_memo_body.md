## Phase 4318: SAE基线配置提案 [2026-12-16 14:20]

### 提案相（零 GPU，无门）

- 背景：P4314 改道后 SAE 基线价值定位=可解释性/稀疏性而非充分性（PCA 已
  是强基线）。
- 盘点：gemma-scope 官方无 gemma-3/4b 版（与现役模型不匹配）；社区字典质
  量参差需甄别；自训需 >3h 授权。**推荐 D→C 链**：先 qwen3-1.7b 参考模型
  小字典验证管线（在盘），成功后 14b/4b 正式字典（proposed 预算）。
- 盘点副产物：qwen3-4b/qwen2-7b/qwen3-1.7b 在盘——规模梯度第三点（族内
  qwen3-4b↔14b+跨代 7b）可直接排 GPU 相；磁盘余 144G。
- next：M2 LOO 泛化框架（GPU）→ 规模梯度第三点（GPU）→ SAE 自训（待授权
  proposed）→ gemma 谱系（proposed）。
