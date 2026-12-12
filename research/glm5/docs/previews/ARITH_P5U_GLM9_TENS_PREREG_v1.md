# ARITH_P5U_GLM9_TENS_PREREG_v1

Phase 3881。P5t（3880）tens 因子全程 flip≈0 的机制切口。**设计混淆先行声明**：P5g/P5t 的反事实 cj=ci+1（只差个位），flip=argmax==cj 度量下 tens patch 即使真承载也无法检出（ci/cj 十位相同，tens 信息同压两 token）。故 P5t 的「tens 不对称」不能证明 tens 无承载——本 phase 用 tens-only 反事实重设计。

## 一、材料与机器

- 材料：few-shot 加法（P5G.FEWSHOT 前缀），反事实改为 **x+10**（a+10+b），pairs=(ci, ci+10)。生成 260 行过滤 ci≤89 后取前 200（保证 ci+10<100 在 token 表内）。a,b≥8 两数两位不变。
- 捕获：WINDOWS=(28, 32, 36)，(b, b+1) + 3877 自检门；tok 表 digit_token_table（index=value）。
- 臂：TENS（十位类 colour_space，三窗）、ONES@L36（个位类，对照：tens-only 对下应≈0）、RAND@L36（16 维随机正交，对照）。dose 1.0 probe-LES，score=flip(argmax==cj)+med(delta)。

## 二、判决门（冻结，按序）

1. floor（few-shot acc）< 0.8 → **MATERIAL-WEAK**。
2. 捕获自检未过 → **MACHINERY-FAIL**。
3. RAND ≥ 0.5 → **RAND-CONFOUND**。
4. ONES@L36 ≥ 0.5 → **ONES-CONFOUND**（异常：ones patch 在 tens-only 对下不应翻转 argmax；如实报告）。
5. TENS max ≥ 0.5 → **TENS-CARRIER-PRESENT**（P5t 不对称=测量设计 artifact；tens 类子空间承载，进位组合/分散编码假说降权）。
6. TENS max < 0.1 → **TENS-ABSENT-CONFIRMED**（tens 真不承载：十位答案经非类均值形式编码，进位组合假说成为主候选）。
7. 其余 → **TENS-WEAK**。

## 三、描述量（不设门）

①ones-carry 分层（个位和≥10 vs <10）在 TENS 最优窗的 flip/med——若承载集中在无进位行，十位编码依赖进位结构；②med 剖面全程；③cap（可投影比）。

## 四、局限（预先声明）

①单任务两位加法；②class-mean 子空间只检验一类编码形式；③c+10 反事实改变 tens 数字本身，未分离「tens 读出」与「tens 计算」位置。

## 五、失败动作

TENS-WEAK → 补 rand 多 seed 与窗加密；ONES-CONFOUND → 查 score 机器与材料泄漏。
