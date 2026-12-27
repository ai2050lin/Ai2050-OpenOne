# 研究交接 · 百万物体颜色优先，增加跨属性对照
**[项目核心研究思路](#L1418)　① 词嵌入的叠加编码与相对编码　② 上下文选择、优先级和动态门控机制**　**测试模型（2026-12-27）**　依 [AGENTS §7.1](AGENTS.md#L273)，后续本机 CUDA 依次测试 Qwen3-14B → GLM-4-9B-Chat-HF → Llama-3.1-8B 基础版。每款进程退出、资源释放后再测下一款，分别校准并报告。历史冻结实验沿用原范围。
更新于 2026-12-27 00:20 · [P4678 共享操作](research/gpt5/docs/AGI_GPT5_MEMO.md#L16905) · [P4677 角色与位置](research/gpt5/docs/AGI_GPT5_MEMO.md#L16852) · [P4676 语言模式与选择](research/gpt5/docs/AGI_GPT5_MEMO.md#L16830) · [P4675 模板与读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L16808) · [P4674 提问差分迁移](research/gpt5/docs/AGI_GPT5_MEMO.md#L16767) · [P4673 问尾与查询](research/gpt5/docs/AGI_GPT5_MEMO.md#L16723) · [P4672 等幅跨名](research/gpt5/docs/AGI_GPT5_MEMO.md#L16677) · [P4671 跨名复用](research/gpt5/docs/AGI_GPT5_MEMO.md#L16630) · [P4670 机制综述](research/gpt5/docs/AGI_GPT5_MEMO.md#L16588) · [P4669 同词焦点](research/gpt5/docs/AGI_GPT5_MEMO.md#L16557) · [P4668 传播长度](research/gpt5/docs/AGI_GPT5_MEMO.md#L16515) · [P4667 共享写入](research/gpt5/docs/AGI_GPT5_MEMO.md#L16480) · [P4666 复用检验设计](research/gpt5/docs/AGI_GPT5_MEMO.md#L16455) · [P4665 跨名与距离](research/gpt5/docs/AGI_GPT5_MEMO.md#L16421) · [P4664 多位置复用](research/gpt5/docs/AGI_GPT5_MEMO.md#L16389) · [P4663 逐层写入与救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L16366) · [P4662 同色近邻](research/gpt5/docs/AGI_GPT5_MEMO.md#L16337) · [P4661 嵌入与路由联合图谱](research/gpt5/docs/AGI_GPT5_MEMO.md#L16310) · [P4660 重读与六方向验证](research/gpt5/docs/AGI_GPT5_MEMO.md#L16234) · [P4659 重读与双方向度量](research/gpt5/docs/AGI_GPT5_MEMO.md#L16177) · [P4658 跨名剂量与反向钳制](research/gpt5/docs/AGI_GPT5_MEMO.md#L16124) · [P4657 去公共方向与双来源](research/gpt5/docs/AGI_GPT5_MEMO.md#L16069) · [P4656 单词变化与跨名救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L16042) · [P4655 梯度转向与问尾干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L16013) · [P4654 问法交叉与反传](research/gpt5/docs/AGI_GPT5_MEMO.md#L15986) · [P4653 跨名检索与自主调用](research/gpt5/docs/AGI_GPT5_MEMO.md#L15951) · [P4652 词形、身份与差异学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L15925) · [P4651 首层梯度与来源干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L15888) · [P4650 嵌入与浅层共同学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L15855) · [P4649 语义场路线评估](research/gpt5/docs/AGI_GPT5_MEMO.md#L15832) · [P4648 多闭环与功能状态前瞻](research/gpt5/docs/AGI_GPT5_MEMO.md#L15769) · [P4645 共享前缀与种加词交叉干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L15615) · [P4643 逐片因果贡献与多路径抵消](research/gpt5/docs/AGI_GPT5_MEMO.md#L15374) · [P4642 双模型跨名反向与梯度漂移](research/gpt5/docs/AGI_GPT5_MEMO.md#L15334) · [P4641 功能状态与新方向预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L15300) · [P4640 RDC 理论复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L15266) · [P4639 四格竞争与漂移预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L15227) · [P4638 条件协方差与跨问保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L15187) · [P4637 分项预报与动态保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L15132) · [P4636 十一色竞争与双向保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L15086) · [P4635 敏感度、跨名与多目标预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L15031) · [P4634 蓍草换参照与跨名检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L14989) · [P4633 路径压缩与蓍草救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L14947) · [P4632 共同差异递推与曲率](research/gpt5/docs/AGI_GPT5_MEMO.md#L14896) · [P4631 物名写入与 K、V 分离](research/gpt5/docs/AGI_GPT5_MEMO.md#L14852) · [P4627 三属性八格图谱](research/gpt5/docs/AGI_GPT5_MEMO.md#L14741) · [P4626 语义场图谱复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L14722) · [P4625 跨名与六层分支](research/gpt5/docs/AGI_GPT5_MEMO.md#L14627) · [P4624 公共位置敏感度与等效保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L14569) · [P4623 二阶交互与跨科保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L14495) · [P4622 梯度漂移与名称学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L14437) · [P4621 下游敏感度与跨物体保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L14393) · [P4620 三属性敏感度与功能保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L14291) · [P4619 十一色边界与干扰预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L14216) · [P4618 跨属性与双向保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L14129) · [P4617 路径交互与自主寻址](research/gpt5/docs/AGI_GPT5_MEMO.md#L14025) · [P4616 整名救援与后段重读](research/gpt5/docs/AGI_GPT5_MEMO.md#L13923) · [P4615 神经元群与跨名救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L13829) · [P4614 颜色图谱评审](research/gpt5/docs/AGI_GPT5_MEMO.md#L13802) · [P4613 跨问预测设计](research/gpt5/docs/AGI_GPT5_MEMO.md#L13759) · [P4612 物名竞争与跨名控制](research/gpt5/docs/AGI_GPT5_MEMO.md#L13667) · [P4611 首位竞争与跨模型救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L13531) · [P4610 首位三坐标救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L13425) · [P4609 跨名绑定与复用](research/gpt5/docs/AGI_GPT5_MEMO.md#L13355) · [P4608 编辑路线复盘](research/gpt5/docs/AGI_GPT5_MEMO.md#L13330) · [P4607 十一色边界与等预算交叉学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L13224) · [P4606 自适应与多色保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L13148) · [P4605 多物体共同学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L13054) · [P4604 先学名后学色](research/gpt5/docs/AGI_GPT5_MEMO.md#L12986) · [P4603 下游敏感度与异名学习](research/gpt5/docs/AGI_GPT5_MEMO.md#L12865) · [P4602 同色双向保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L12767) · [P4601 研究路线调整](research/gpt5/docs/AGI_GPT5_MEMO.md#L12719) · [P4600 跨参照递推](research/gpt5/docs/AGI_GPT5_MEMO.md#L12642) · [P4599 跨位置计算与联合救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L12544) · [P4598 动态系数与新科救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L12452) · [P4597 功能敏感子空间](research/gpt5/docs/AGI_GPT5_MEMO.md#L12382) · [P4596 整名重建](research/gpt5/docs/AGI_GPT5_MEMO.md#L12272) · [P4595 交叉读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L12198) · [P4594 整体机制辨识](research/gpt5/docs/AGI_GPT5_MEMO.md#L12106) · [P4593 跨科复用和逐片因果](research/gpt5/docs/AGI_GPT5_MEMO.md#L12012) · [P4592 六源 K/V 交互检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L11918) · [P4591 语义场假说审查](research/gpt5/docs/AGI_GPT5_MEMO.md#L11878) · [P4590 键值配对与干预预测](research/gpt5/docs/AGI_GPT5_MEMO.md#L11811) · [P4589 例外与跨名救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L11759) · [P4588 花色竞争实测](research/gpt5/docs/AGI_GPT5_MEMO.md#L11695) · [P4587 复用与竞争](research/gpt5/docs/AGI_GPT5_MEMO.md#L11669) · [P4586 语境交互方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L11642) · [P4585 改色干扰](research/gpt5/docs/AGI_GPT5_MEMO.md#L11613) · [P4584 可塑性方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L11586) · [P4583 历史选择和同色扩样](research/gpt5/docs/AGI_GPT5_MEMO.md#L11515) · [P4582 低秩递推盲测](research/gpt5/docs/AGI_GPT5_MEMO.md#L11422) · [P4581 联合盲验方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L11386) · [P4580 整名 V 与分头干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L11274) · [P4579 QKV 与前段历史](research/gpt5/docs/AGI_GPT5_MEMO.md#L11123) · [P4578 固定状态与物名重读](research/gpt5/docs/AGI_GPT5_MEMO.md#L11033) · [P4577 交叉验证与七处读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L10890) · [P4576 新属与跨层钳制](research/gpt5/docs/AGI_GPT5_MEMO.md#L10802) · [P4575 逐片递推与双单元](research/gpt5/docs/AGI_GPT5_MEMO.md#L10714) · [P4574 名称增量与单元功能](research/gpt5/docs/AGI_GPT5_MEMO.md#L10620) · [P4435 阶段方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L859) · [P4438 历史复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L994) · [P4439 物名直读](research/gpt5/docs/AGI_GPT5_MEMO.md#L1074) · [P4440 跨问法与部位反例](research/gpt5/docs/AGI_GPT5_MEMO.md#L1183) · [P4441 单矩阵局部写入界](research/gpt5/docs/AGI_GPT5_MEMO.md#L1252) · [P4442 公式勘误](research/gpt5/docs/AGI_GPT5_MEMO.md#L1341) · [P4443 跨题保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L1356) · [P4444 单列与门控](research/gpt5/docs/AGI_GPT5_MEMO.md#L1394) · [P4445 舍入歧义与采集方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L1460) · [P4446 整体保护与单参数筛选](research/gpt5/docs/AGI_GPT5_MEMO.md#L1508) · [P4447 加法解释与保护冲突](research/gpt5/docs/AGI_GPT5_MEMO.md#L1564) · [P4448 五处局部写入复算](research/gpt5/docs/AGI_GPT5_MEMO.md#L1611) · [P4449 保护冲突判据与归档断点](research/gpt5/docs/AGI_GPT5_MEMO.md#L1684) · [P4450 西瓜的最小保护冲突](research/gpt5/docs/AGI_GPT5_MEMO.md#L1751) · [P4451 截断与负漂移](research/gpt5/docs/AGI_GPT5_MEMO.md#L1839) · [P4452 西瓜三道保护题](research/gpt5/docs/AGI_GPT5_MEMO.md#L1905) · [P4453 原始色词分数和 B34](research/gpt5/docs/AGI_GPT5_MEMO.md#L1970) · [P4454 第 9998 号单元因果检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L2053) · [P4455 白色首词与上投影来源](research/gpt5/docs/AGI_GPT5_MEMO.md#L2114) · [P4456 共享白色效应和调分反例](research/gpt5/docs/AGI_GPT5_MEMO.md#L2192) · [P4457 完整乘积和新题反例](research/gpt5/docs/AGI_GPT5_MEMO.md#L2272) · [P4458 内外互换和 9998 路径](research/gpt5/docs/AGI_GPT5_MEMO.md#L2340) · [P4459 共同九项与颜色干扰](research/gpt5/docs/AGI_GPT5_MEMO.md#L2440) · [P4460 单元通道与保护失败](research/gpt5/docs/AGI_GPT5_MEMO.md#L2542) · [P4461 部位与物名传递](research/gpt5/docs/AGI_GPT5_MEMO.md#L2644) · [P4462 同白互换与后续校正](research/gpt5/docs/AGI_GPT5_MEMO.md#L2770) · [P4463 物名嵌入与条件寻址方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L2880) · [P4464 双名称与 9998 交换](research/gpt5/docs/AGI_GPT5_MEMO.md#L2956) · [P4465 全位置干预与误伤预测](research/gpt5/docs/AGI_GPT5_MEMO.md#L3026) · [P4466 九列下界与多列寻址](research/gpt5/docs/AGI_GPT5_MEMO.md#L3099) · [P4467 同属干扰与前文回读](research/gpt5/docs/AGI_GPT5_MEMO.md#L3178) · [P4468 嵌入与回读方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L3276) · [P4469 物名回读与 9998](research/gpt5/docs/AGI_GPT5_MEMO.md#L3335) · [P4470 分层头与跨科检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L3394) · [P4471 早层分支与联合复原](research/gpt5/docs/AGI_GPT5_MEMO.md#L3493) · [P4472 原生单元](research/gpt5/docs/AGI_GPT5_MEMO.md#L3580) · [P4473 单题寻址](research/gpt5/docs/AGI_GPT5_MEMO.md#L3698) · [P4474 同色复原](research/gpt5/docs/AGI_GPT5_MEMO.md#L3844) · [P4475 同属异色与 9998](research/gpt5/docs/AGI_GPT5_MEMO.md#L3958) · [P4476 双名称定位与单列读出](research/gpt5/docs/AGI_GPT5_MEMO.md#L4056) · [P4477 近邻误配与局部保护](research/gpt5/docs/AGI_GPT5_MEMO.md#L4149) · [P4478 最坏干扰与整句定位](research/gpt5/docs/AGI_GPT5_MEMO.md#L4227) · [P4479 物名读入与 9998 恢复](research/gpt5/docs/AGI_GPT5_MEMO.md#L4349) · [P4480 逐层预报与单元复原](research/gpt5/docs/AGI_GPT5_MEMO.md#L4444) · [P4481 输入行与三名称](research/gpt5/docs/AGI_GPT5_MEMO.md#L4540) · [P4482 共享部位与跨名称](research/gpt5/docs/AGI_GPT5_MEMO.md#L4627) · [P4483 浅中层分段方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L4698) · [P4484 中性前缀与条件读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L4753) · [P4485 整名与异名救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L4808) · [P4486 个体差和门控](research/gpt5/docs/AGI_GPT5_MEMO.md#L4889) · [P4487 部位复用与物种差](research/gpt5/docs/AGI_GPT5_MEMO.md#L4974) · [P4488 单题与物名内容](research/gpt5/docs/AGI_GPT5_MEMO.md#L5066) · [P4489 物名 V 来源与上游干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L5153) · [P4490 独立定位与精度复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L5262) · [P4491 花果交叉与异名校正](research/gpt5/docs/AGI_GPT5_MEMO.md#L5376) · [P4492 固定物名与 9998](research/gpt5/docs/AGI_GPT5_MEMO.md#L5490) · [P4493 单元、末位与异名干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L5605) · [P4494 身份与颜色响应](research/gpt5/docs/AGI_GPT5_MEMO.md#L5704) · [P4495 物名传播与剂量](research/gpt5/docs/AGI_GPT5_MEMO.md#L5819) · [P4496 大扰动的非线性与变色预警](research/gpt5/docs/AGI_GPT5_MEMO.md#L5919) · [P4497 B11 单元干预与跨名识别](research/gpt5/docs/AGI_GPT5_MEMO.md#L6046) · [P4498 同色近邻和花果选择](research/gpt5/docs/AGI_GPT5_MEMO.md#L6130) · [P4499 查询竞争与末段读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L6248) · [P4500 早期名称投影和同色误认](research/gpt5/docs/AGI_GPT5_MEMO.md#L6348) · [P4501 物种与部位的交叉干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L6409) · [P4502 花果部位来源与 B34 双向置换](research/gpt5/docs/AGI_GPT5_MEMO.md#L6487) · [P4503 B25 的部位词、值头与条件响应](research/gpt5/docs/AGI_GPT5_MEMO.md#L6569) · [P4504 固定部位信号与物种来源](research/gpt5/docs/AGI_GPT5_MEMO.md#L6633) · [P4505 更正前文交换与原始问答对照](research/gpt5/docs/AGI_GPT5_MEMO.md#L6716) · [P4506 末位、双头与后文值](research/gpt5/docs/AGI_GPT5_MEMO.md#L6805) · [P4507 上游预报与单元中介方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L6881) · [P4508 单元双向传递与早段预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L6910) · [P4509 非白单元和上游写入](research/gpt5/docs/AGI_GPT5_MEMO.md#L6970) · [P4510 原位交换与异名](research/gpt5/docs/AGI_GPT5_MEMO.md#L7029) · [P4511 双头与受体分离](research/gpt5/docs/AGI_GPT5_MEMO.md#L7074) · [P4512 两层部位重读与近邻差异](research/gpt5/docs/AGI_GPT5_MEMO.md#L7125) · [P4513 部位权重与跨名验证](research/gpt5/docs/AGI_GPT5_MEMO.md#L7174) · [P4514 同属异色与位置复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L7227) · [P4515 主色记录与跨名预测](research/gpt5/docs/AGI_GPT5_MEMO.md#L7280) · [P4516 改名预测与物种例外](research/gpt5/docs/AGI_GPT5_MEMO.md#L7335) · [P4517 原生分解与提前预测](research/gpt5/docs/AGI_GPT5_MEMO.md#L7388) · [P4518 两头配对与寻址](research/gpt5/docs/AGI_GPT5_MEMO.md#L7441) · [P4519 物名读取与共享响应](research/gpt5/docs/AGI_GPT5_MEMO.md#L7484) · [P4520 物名来源和跨名花色](research/gpt5/docs/AGI_GPT5_MEMO.md#L7529) · [P4521 异名信号与保护反例](research/gpt5/docs/AGI_GPT5_MEMO.md#L7608) · [P4522 理论复核与绑定方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L7682) · [P4523 跨名预报与干扰](research/gpt5/docs/AGI_GPT5_MEMO.md#L7723) · [P4524 新异名与干扰](research/gpt5/docs/AGI_GPT5_MEMO.md#L7762) · [P4525 同属异色与统一调分上限](research/gpt5/docs/AGI_GPT5_MEMO.md#L7811) · [P4526 跨名分差与误选预警](research/gpt5/docs/AGI_GPT5_MEMO.md#L7874) · [P4527 单名定位与扩库](research/gpt5/docs/AGI_GPT5_MEMO.md#L7936) · [P4528 扩库失位与换名](research/gpt5/docs/AGI_GPT5_MEMO.md#L8001) · [P4529 换名与两路误选](research/gpt5/docs/AGI_GPT5_MEMO.md#L8071) · [P4530 误选来源与保护上限](research/gpt5/docs/AGI_GPT5_MEMO.md#L8142) · [P4531 换名与竞争上限](research/gpt5/docs/AGI_GPT5_MEMO.md#L8222) · [P4532 轮换与同属反例](research/gpt5/docs/AGI_GPT5_MEMO.md#L8276) · [P4533 双侧换名](research/gpt5/docs/AGI_GPT5_MEMO.md#L8348) · [P4534 同属异色](research/gpt5/docs/AGI_GPT5_MEMO.md#L8404) · [P4535 竞争色与同色互换](research/gpt5/docs/AGI_GPT5_MEMO.md#L8449) · [P4536 三株分差](research/gpt5/docs/AGI_GPT5_MEMO.md#L8498) · [P4537 花色与行为上限](research/gpt5/docs/AGI_GPT5_MEMO.md#L8572) · [P4538 物种辨认与共同偏色](research/gpt5/docs/AGI_GPT5_MEMO.md#L8660) · [P4539 干预边界与方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L8716) · [P4540 双头阻断与救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L8752) · [P4541 双头与名称前文](research/gpt5/docs/AGI_GPT5_MEMO.md#L8805) · [P4542 嵌入与首块因果检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L8854) · [P4543 首块嵌入计算](research/gpt5/docs/AGI_GPT5_MEMO.md#L8916) · [P4544 浅层重复读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L8977) · [P4545 物名全段读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L9048) · [P4546 上下文优先级方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L9136) · [P4547 首块读取与相对编码](research/gpt5/docs/AGI_GPT5_MEMO.md#L9189) · [P4548 首块输入方向、单元预测和因果检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L9245) · [P4549 跨名身份与双候选选择](research/gpt5/docs/AGI_GPT5_MEMO.md#L9350) · [P4550 跨名定位与真实词片阻断](research/gpt5/docs/AGI_GPT5_MEMO.md#L9441) · [P4551 早层读取与跨名救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L9525) · [P4552 首四块选头与三名称](research/gpt5/docs/AGI_GPT5_MEMO.md#L9605) · [P4553 跨名身份与首两块单元预报](research/gpt5/docs/AGI_GPT5_MEMO.md#L9663) · [P4554 跨名检索与俗名读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L9728) · [P4555 跨名配对与上下文干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L9801) · [P4556 物名内部聚合与上下文调用](research/gpt5/docs/AGI_GPT5_MEMO.md#L9852) · [P4557 跨名参照、门控递推与查询干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L9939) · [P4558 跨名错配和分段读取](research/gpt5/docs/AGI_GPT5_MEMO.md#L10014) · [P4559 物名中层写入和跨名检验](research/gpt5/docs/AGI_GPT5_MEMO.md#L10084) · [P4560 浅层切断、双名联合和跨科映射](research/gpt5/docs/AGI_GPT5_MEMO.md#L10143) · [P4561 B0 与 B2 注意力头、跨名救援和焦点分路](research/gpt5/docs/AGI_GPT5_MEMO.md#L10206) · [P4562 颜色图谱的决策与覆盖缺口](research/gpt5/docs/AGI_GPT5_MEMO.md#L10277) · [P4563 颜色图谱与跨段干预](research/gpt5/docs/AGI_GPT5_MEMO.md#L10301) · [P4564 颜色群体图谱优化方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L10338) · [P4565 群体复用图谱与三维联查](research/gpt5/docs/AGI_GPT5_MEMO.md#L10377) · [P4566 B12 三头因果检验与逐物体图谱](research/gpt5/docs/AGI_GPT5_MEMO.md#L10422) · [P4568 跨名证据纠偏与条件路由](research/gpt5/docs/AGI_GPT5_MEMO.md#L10473) · [P4569 B0–7 跨名检索、门控救援与逐层图谱](research/gpt5/docs/AGI_GPT5_MEMO.md#L10508) · [P4570 物名联合计算与中层分支交叉救援](research/gpt5/docs/AGI_GPT5_MEMO.md#L10541) · [P4573 公式与验证边界](research/gpt5/docs/AGI_GPT5_MEMO.md#L10574)。两个目标都未解决。P4439 的直读恢复不能外推为稳定的部位选择或可改写的参数。

**从[第 237 节 P4678](#L2346)继续。** [P4677 角色与位置](#L2340)。 [P4676 语言模式](#L2335)。 [P4675 模板与读取](#L2330)。 [P4674 跨物体差分](#L2324)。 [P4673 问尾与查询](#L2317)。 [P4672 等幅跨名](#L2310)。 [P4671 跨名复用](#L2303)。 [P4670 机制综述](#L2297)。 [P4669 同词焦点](#L2291)。 [P4668 传播长度](#L2285)。 [P4667 共享写入](#L2278)。 [P4666 设计](#L2272)。 [P4665 跨名与距离](#L2266)。 [P4664 多位置复用](#L2260)。 [P4663 逐层写入](#L2254)。 [P4662 同色近邻](#L2248)。 [P4661 联合图谱设计](#L2242)。 [P4660 K/V 与局部结构](#L2235)。 [P4659 重读与双方向](#L2228)。 [P4658 跨名剂量](#L2221)。 [P4657 个体残差](#L2214)。 [P4656 单词变化与跨名救援](#L2208)。 [P4655 梯度转向与问尾干预](#L2201)。 [P4654 问法交叉与反传](#L2194)。 [P4653 跨名检索与自主调用](#L2187)。 [P4652 词形与差异学习](#L2180)。 [P4651 共同学习](#L2174)。 [P4650 嵌入与浅层共同学习](#L2168)。 [P4649 跨情境选择](#L2162)。 [P4648 多闭环与功能状态](#L2155)。 [P4645 固定属名前缀因果结果](#L2142)。 [P4643 逐片因果贡献与多路径抵消](#L2129)。 [P4642 双模型跨名反向与梯度漂移](#L2122)。 [P4641 功能状态与新方向预报](#L2116)。 [P4640 RDC 理论复核](#L2111)。 [P4639 四格竞争与漂移预报](#L2105)。 [P4638 条件协方差与跨问保护](#L2099)。 [P4637 分项预报与动态保护](#L2093)。 [P4636 十一色竞争与双向保护](#L2087)。 [P4635 敏感度、跨名与多目标预报](#L2081)。 [P4634 蓍草换参照与跨名检验](#L2075)。 [P4633 路径压缩与蓍草救援](#L2069)。 [P4632 共同差异递推与曲率](#L2063)。 [P4631 物名写入与 K、V 分离](#L2057)。 [P4627 三属性八格图谱](#L2051)。 [P4626 语义场方案](#L2045)。 [P4625 六层分支](#L2038)。 [P4624 公共位置](#L2030)。 [P4623 二阶交互](#L2022)。 [P4622 梯度漂移与名称学习](#L2014)。 [P4621 下游敏感度与跨物体保护](#L2007)。 [P4620 三属性敏感度与功能保护](#L2001)。 [P4619 十一色边界与干扰预报](#L1995)。 [P4618 跨属性与双向保护](#L1989)。 [P4617 路径交互与自主寻址](#L1983)。 [P4616 整名救援与后段重读](#L1977)。 [P4615 神经元群与跨名救援](#L1971)。 [P4614 颜色图谱评审](#L1966)。 [P4613 跨问预测设计](#L1961)。 [P4612 物名竞争与跨名控制](#L1955)。 [P4611 首位竞争与跨模型救援](#L1948)。 [P4610 首位三坐标救援](#L1941)。 [P4609 跨名绑定与复用](#L1934)。 [P4608 编辑路线复盘](#L1928)。 [P4607 十一色边界与等预算交叉学习](#L1921)。 [P4606 自适应与多色保护](#L1914)。 [P4605 多物体共同学习](#L1907)。 [P4604 先学名后学色](#L1900)。 [P4603 下游敏感度与异名学习](#L1893)。 [P4602 同色双向保护](#L1886)。 [P4601 研究路线调整](#L1879)。 [P4600 跨参照递推](#L1872)。 [P4599 跨位置计算与联合救援](#L1865)。 [P4598 动态系数与新科救援](#L1858)。 [P4597 功能敏感子空间](#L1851)。 [P4596 整名重建](#L1845)。 [P4595 交叉读取](#L1839)。 [P4594 方案](#L1834)。 [P4593 跨科复用](#L1828)。 [P4592 六源](#L1822)。 [P4591 方案](#L1817)。 [P4590 键值配对](#L1810)。 [P4589 例外筛选](#L1803)。 [P4588 竞争](#L1796)。 [P4587 方案](#L1790)。 [P4586 语境交互](#L1784)。 [P4585 改色](#L1777)。 [P4584 方案](#L1771)。[P4583 实测](#L1764)。[P4582 低秩递推](#L1757)。[P4581 评估方案](#L1752)。[P4580 整名 V](#L1745)。[P4579 固定入口](#L1738)。[P4578 分段重读](#L1731)。[P4577 交叉验证](#L1724)。[P4576 新属与双单元](#L1716)。[P4575 逐片递推](#L1708)。[P4574 测量校准](#L1700)。[P4573 公式与验证边界](#L1682)。[第 135 节 P4571](#L1674)已有分隔符与距离对照，[第 134 节 P4570](#L1664)已有分支和七位置救援。复用[第 133 节 P4569](#L1654)的实时 up 对照与逐层阻断。复用[第 132 节 P4568](#L1644)的字段更正与检索定义。复用[第 131 节 P4567](#L1632)原始产物时按第 132 节更正解释。复用[第 130 节 P4566](#L1622)的逐物体图和三头精度对照。复用[第 129 节 P4565](#L1612)的群体复用图与原始配对。复用[第 128 节 P4564](#L1604)的分析边界。复用[第 127 节 P4563](#L1594)的本机图谱和干预结果。复用[第 126 节 P4562](#L1586)的范围与材料约束。复用[第 125 节 P4561](#L1574)的头部干预与前缀分路结果。复用[第 124 节 P4560](#L1564)的单侧检索及早层候选来源。复用[第 123 节 P4559](#L1554)的已答对材料及逐物名单。复用[第 122 节 P4558](#L1544)的分段读取、历史名及配平对照。复用[第 121 节 P4557](#L1532)的浅层递推和上下文配平。复用[第 120 节 P4556](#L1520)的物种、问法和初始消融。复用[第 119 节 P4555](#L1508)的 88 种和 17 种名单。复用[第 118 节 P4554](#L1496)的单名对照、三名检索和路径。复用[第 117 节 P4553](#L1484)的三名材料、门控对照和头名单。复用[第 116 节 P4552](#L1472)的 16 头及共同末片材料。复用[第 115 节 P4551](#L1460)的共同末片、无列表干预及 dose 修正。复用[第 114 节 P4550](#L1448)的 124 种名单和分路结果。复用[第 113 节 P4549](#L1438)冻结头和旧物种。复用[第 112 节 P4548](#L1426)的首块及同物配对结果。保留[第 110 节](#L1412)的几何边界和[第 109 节](#L1404)的优先级对照。实测恢复从[第 108 节](#L1394)查 P4545 final、baseline、effects、cross、contrast、tail。补物名前段单独传递与末片交互，保留 3 科 8 种。P4544 复用 routes、predict、rebuild、regen、length。P4543 复用 replay、heads、frame、formula、matched。P4542 复用 chain、endpoint、direction、preference、transfer。P4541 复用 source、early、windows、law 和 epochs。P4540 查 eval、pairs、literal、equal、mean，停三单元救援。P4539 查 proposal。P4538 查 queue、sources、anchor、switch、linked。P4537 查 repair、revised、collision、contrast、grouping_v2。P4536 查 precision、quartet、score、supply。P4535 查 bounds、matched、triples、aliases。P4534 查 coverage、assignment、specificity 与 supply。P4533 查 score、restricted、profiles、identity。P4532 查 rotation、samecolor、ceilings、recurrence。P4531 用 p4531_recover.arr31 读 recovered，勿重启 capture。P4530 查 ordering、envelope、trajectory、account、units。P4529 查 bounds、selectors、natural、trajectory、forecast。P4528 查 isolate、third、trace、rivals、normalize。P4527 查 competition、background、expansion、exposure、color 和 guard。P4526 查 profile、forecast、repanel、frontier 和 separation。留科 428 种的同属分差同名换序可预测，换名收益接近零。优先补拼写相似度打平或误导的强参考，检验超出词形的单名增益。停调同批误选阈值。P4525 查 contrast、ceiling、identity 和 guard。583 种中 1,316 对同属异色仅 1 对八问全中。11 组统一调分保住原稳定种时上限 1 对。下一步检验个体分差能否跨名预测，补双名无重叠的强参考。P4524 查 interference、mixed 和 matched，勿与该轮 480 种合计。P4523 查 forecast、boundary 和 alias_fixed。 先读 P4521 audit、views、reference、coverage、select。复用新增 48 对和两种繁缕的外部干扰反例，追踪跨名称目标与最坏干扰。暂不改权重。P4520 查 suffix、guard、forecast。P4519 查 attention、shared、guard、scale。P4518 查 route_fixed、controls、neighbors。P4517 查 matched、trace、added，复用 native。P4516 查 audit、behavior、matched、transfer、prefix、layers。复用 7 种纠正与 7 种反向案例。属名差能预报改名偏移，跨名个体增量未过门。P4515 查 audit、references、facts、named、residual、influence、challenge。Cornus 是候选，Linum 是偏误对照。暂不动参数。P4514 查 audit、corrected、paired、right。该轮同属异色两种名称两问法双物均对 0/85，先补可靠事实与例外对照。旧左补齐有长度相关误差，复用前核对同前缀。P4513 查 final、audit、reliability、names、common 和 test。第三问法已开封，三位置全层原场可复用。P4512 查 final、audit、specificity、response、limits，K/V 分解已做。 P4511 先查 final、complete、audit 和 basis_score，分离已完成。P4510 从 audit、comparison、prediction、consistency、profile 恢复。 P4509 依次查 field、secondary、split、scores、bridge，材料用 review。 P4507 已执行。读取 P4508 的 probe、cube、predict、identity、direct 和 guard，排除 contrast。复核 P4506 时读取其 的 replay（排除 entry）、suffix、cross、unit 和 counter，按物名供体索引。overlap 和 risk 依接收题索引，变换用 XOR 2。P4506、P4508 和 P4509 的离线范围分别记录，不作长期豁免。P4505 原题 plain 的原始数组及 report 结果。修正压力条件用 repair、compare，定位用 windows、alias。P4504 可用 routes、fixed、identity、risk，旧半段交换已更正。P4503 用 split、groups、bridge、partners、impact，排除 positions。P4502 用 keys、transfer、white，routes 读分数用 channel 汇总，block 未启动。P4501 复用 field、mix。P4500 用 replay，排除 intervene。P4499 复用 field、chain。P4498 用 aligned，排除 bridge。P4497 的 forecast 只用 dense 核准部分。P4496 用 finite2，排除满档 M。P4495 用 stream、paths。P4494 向量分数用 orientation。P4492 白色只读 hue，P4491 异名只读 matched。按功能划分浅中层，不设固定截止层。只做颜色。按用户要求跳过中心归档。保留[同色双向验收材料](tests/gpt5/result/p4439/guards/pairs.jsonl)。第 5、11 节仅保留原号恢复资料。

- **目标一**　不在题面给颜色，解释参数如何支持物体、部位、状态的颜色分布，比较共享、直接记忆和例外修正。百万按可核验的不同物义计，问法、译名、部位、照片和生成样本均不扩充物义数。
- **目标二**　同一基线分别改 A 保 B、改 B 保 A。新进程只加载合并后的权重副本和原分词器，换问法仍有效，保护同色近邻、同物其他部位和状态、其他颜色与相关非色事实。原模型只读。两项目标都通过独立复核后才评估其他目标。
- **暂停**　多步推理、交换或换牌、语法、通用字典训练及旧队列。依据 2026-12-24 指令，增加花期等知识属性对照以检查单域偏差，颜色仍是主验收。现有给色实验仅作颜色研究的对照。旧文件的待跑、授权和机器占用信息不可作为当前状态。

## 1. 开工和收尾

每轮同时核对 [AGENTS 第 0 节第 15、17、18 条](AGENTS.md#L33) 与本文件。规则和范围变化当轮同步两处，动态结论、阻塞和下一项在这里更新。证据细节按工作线记入 MEMO。 每次 LLM 测试收尾按 [AGENTS 第 0 节第 8 条](AGENTS.md#L24) 在最终回复和测试记录中默认填写五栏。涉及因果归因、权重编辑或预设标准的验收时，补填「对照与判定标准」。 测试收尾按 [AGENTS 第 0 节第 10 条](AGENTS.md#L26) 只保留测试数据、复现脚本和最终数值。复核关键结果后清理本轮可重建且无活跃依赖的中间文件，记录释放空间。GPT5 工作只追加 [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md)，取号和追加均显式指定 `--target gpt5`。只读 [GLM5 历史](research/glm5/docs/AGI_GLM5_MEMO.md#L24112)。保留[改版前完整交接](research/gpt5/docs/archive/HANDOFF_before_P4438_20261218.md)供核查旧路径、失败案例和附注，原队列已停用。

**先查重。** 用[逐号索引](research/gpt5/docs/GLM5_PHASE_3794_4427_INDEX.md)搜编号、代号和判决，再核原文勘误、脚本与本地原件。依 [§6.2](AGENTS.md#L245) 向受信中心比对采集键和分析键。相同结论直接引用。换统计口径先复用原件，登记 `analysis_only`。仅当复核能改变判断、区分混杂或补足独立复现时才动用新预算。运行前固定模型身份、家族切分、读出、对照、阈值和功效。先查盘，单机 CUDA 单模型串行。归档须核对清单和读回，技术成功与科学审定分开。旧材料一律按已暴露处理。

## 2. GLM5 P3794–4427 怎样复用

原文第 24112 行至区间末尾，634 个编号位中有 619 个独立二级标题号。674 个匹配标题中有 55 个同号双标题。理论、工程、计划和复算穿插，不能据此推算颜色实验数。15 个无独立标题号见索引。P3840 在 P3843 内重申，P3949 改 P3950。P4418 中止、P4419–4420 原计划暂停，P4423 的双部分任务实际见 P4426。

### 已做过的通路研究与方法校准

| 区间与复查锚点 | 关键发现 | 本阶段用法与停做条件 |
|---|---|---|
| P3794–3815 · C12、C13、I1、E4a | P3795、3803 中 Qwen3-4B 屏蔽错误教学片段后，80/80 回到原预测，原预测只有 73 个对。P3814 GLM 的误导翻转从 33.75% 降到 0。P3810–11 阻断多个层段有交互。P3798–99 注入对角自身偏弱。 | 仅解释**题面教学**依赖。先测无提示先验，保留随机跨度。单层效应不能直接相加，阳性对照太弱时停判。 |
| P3816–3836 · C18–21、P2 | 链式任务、训练检查点、词面竞争和归一化。P3827 几何与答对率可分离，P3832 改增益可动分差却难改准确率。 | 仅沿用格式、词形和竞争答案校准。停止链式试验及训练史扫描。 |
| P3837–3858 · P3 | P3838、3843 格式内可分与跨格式失配并存。P3855 GLM 在 198 对材料上做颜色子空间替换，L30 翻转 0.551，L36、L38 达 1，L38 最强对照 0.106。 | 保留晚层读出窗口做对照。人为提供反事实来源能改输出，仍未确定自然事实的位置。 |
| P3859–3880 · P5 | P3860 前 256 个所选单元替换 0/990 翻转，P3864 扩至 2048 仍 0/1188。P3877 发现捕获误取嵌入，P3866、3868、3869、3871、3872、3874 受影响的承载判决作废。P3879 修后，材料 A 的 L32 颜色与联合子空间为 0.845、0.835，L36 均为 1。 | 单元选择法的负结果有范围。禁止只扩大相同名单，禁止复用损坏的捕获。查块前后位置、跨行方差、范数和零剂量。 |
| P3881–3917 · 检索与比较任务交错 | P3891 重置词位可以强改注意力，翻转为零。P3895 同类替代亦有效。P3911 样本内插值作废，P3912、3917 检索位移留出预测两次 R² 约 0.92。 | 分开问物名身份、属性词类、响应传播与最后答案。不从检索几何推断权重地址。 |
| P3900–4005 · 层级、首位置和补偿 | P3902、3943、3950–54 纠正位置、捕获及首位大激活解释。P3991 将 P3988 的参数对齐降为几何观察。 | 防止把首词、长度、格式或补偿通路当作物体知识。参数邻近还须独立干预。 |
| P4006–4115 · 模板、范数与词法 | P4020 的类别任务中句框解释 62%–90% 差分方差。P4036 行为门失败。P4061、4070、4076 区分类别、个体与范数效应。P4092 未达材料门。 | 颜色问题另做留句式、等长、同范数和词面基线。禁止把类别结果直接算进颜色机制。 |
| P4116–4236 · 头图谱、可读性与行为 | P4142 第二锁箱仅 1/4 族全过。P4161 核对头编号，P4197、4202、4222 提示读出、剂量及补空间会改变解释。 | 已开封材料只做诊断。独立报告状态、完整答案和保护损伤。 |
| **P4237** · 参数地址 | 64 例、161 臂。40 层 K/V 的 80 个单层置换均未过门，四层联合也未给出单点地址。裸嵌入重置同时擦除了上下文加工。 | 停做相同的 asked/placebo 置换。限于已测材料和干预，不能排除所有单参数作用。新候选须预测具体未见损伤。 |
| P4238–4328 · 层级与组织 | P4246 与 P4410 的层级可压缩性随模型变化。P4255 的实体链跨模型不一致。P4284、4305、4306 的四因素设计有迁移价值。P4327 换帧盲测失败或部分通过。 | 复用全因子拆分与独立留出。层级角度不能推出零存储成本。 |
| P4329–4411、4416 · 生成和字典 | P4338、4354、4359、4400 说明给定状态、自由生成和第三候选竞争要分列。P4409、4416 重构未达门。P4411 的接口等价由 P4421–22 降级。 | 只沿用分层评分、随机对照与跨模型限制。停止扩字典和同读出自证。 |

### 最接近两个目标的颜色实验

| 历史结果 | 纠错及采用结论 |
|---|---|
| [P4412](tests/glm5/result/p4412_color_axis/report_main.json) · GLM L39，13×8 显式给色 | 八个中心化色均值至多七维，90% 能量需五维，原低维门 ≤4 未过。典型色注入相对形状／尺寸对照约 23 倍，最大单轴余弦 0.271。P4438 保留共同变化，六色整体置换时 232/720 与观测同样或更极端。**统一谱序未获支持**，更不能据此给每个物体分配存储坐标。 |
| [P4413](tests/glm5/result/p4413_part_state_slots/report_main.json)、4414、4421–22、4425、4427 · 6 实体×3 状态×3 部位×5 色 | 同一 270 句反复分析。主效应后剩 30.09%，含二阶后剩 8.85%。P4425 对齐未过更严格的槽标签置换门。[P4429](research/gpt5/docs/AGI_GPT5_MEMO.md#L53) 90 折留组合误差从加性 0.3380 降至全二阶 0.1865。真截断秩一 0.2284、秩二 0.2120，撤回无损说。已知实体留组合不等于留新物体。 |
| [P4415](tests/glm5/result/p4415_slot_axis_inject/report_main.json) · 另六种水果的 36 句 | 块 21 后到 39 有 18 个后续块。特异性仅 1/3 通过，随机响应偏高。P4438 复得投影和偏差中位 3.83%，全向量交互残差除以两个单臂位移长度之和为 24.32%。两个量分母和空间各异。 |
| [P4417](tests/glm5/result/p4417_obj_attr_edit/report_main.json)、4424 · 全局红改黑 | 54 条写红，基线首选红 47 条，均翻黑。0.001 来自近正交方向的投影比。P4438 在每句均施加一倍方向，原来唯一答对黄绿白的 153 条中，110 条转黑、4 条并列。只取跨次末态完全相同者，106/135 转黑。**仅保留为全局读出对照。** |
| [P4426](tests/glm5/result/p4426_selective_bind_edit/report_main.json) · 同一西瓜两问 | 17 组四倍方向改瓤 12、保皮 11、共同 7，保护门失败。原偏置只改目标问。P4429 两问统一调分并留一实体校准，共同成功 13/17。已测部分选择性，尚未解决。 |

后续只取与当前目标直接有关的订正。P4429 的 14 列规则能利用题面两色预测候选赢家，内部状态仍有大残差。P4431 的同色双向检验已跑，Qwen3-14B 由指定写入位置的 96/119 降至所测自动定位的 14/119。P4432–4434 的后续任务暂停。历史理论以 [v3.62 勘误](research/glm5/docs/previews/THEORY_COMPOSITION_v3.62.md) 约束 v5、v6 解读。八色固定时，已编号对象的直接列表也只需每项三比特。共享颜色方向、按对象检索和现场计算可以共存。

## 3. P4438 起点 · 无给色的同色对象

复用 P3771 的 Qwen3-14B、CoDa 英文旧题，195 物名×2 问法。192 个符合原 Single、非独立色词和唯一人类众数筛选，141 个双问在 11 色中胜出，112 个还满足两问全词表首词落入目标词组。它们是开发候选。blueberry、whiteboard 等内含色词仍需审查。没有自由生成或部位事实认证。

**西瓜示例。** 两问中西瓜的绿领先紫 10.43、12.84，黄瓜为 14.99、15.56。统一给紫加 13 就能让西瓜变紫且黄瓜仍绿。反向无法用同一类偏置只改黄瓜。112 个中有 110 个能配对，共 961 个同色物名对。每对枚举 10 个新色，9,610 种条件中 6,849 种在一个方向可走此捷径，2,761 种两方向都不可。共用物名，不能当成独立试验。这个计算用了已知分差，仅作为排除捷径的上界。

**同一物体上同时核对两个结果。** 按原色和两问物名词元数分组，每组至少三个，剩 87 个物名、11 组。取既有 8 个头的输出，按组和问法分别中心化，平均余弦与另一问法匹配。表中身份须双向最近邻均正确，颜色须两问均为人类众数色组唯一胜者。

| Qwen 已存干预 | 身份与颜色都对 | 仅身份对 | 仅颜色对 | 均未通过 |
|---|---:|---:|---:|---:|
| 不遮挡的重算对照 | 86 | 1 | 0 | 0 |
| 全 40 层阻断答前位置对物名的直接读取 | 52 | 32 | 2 | 1 |
| 同宽度随机遮挡一 | 86 | 1 | 0 | 0 |
| 同宽度随机遮挡二 | 87 | 0 | 0 | 0 |

这 32 个在不遮挡时颜色也都对。香蕉在其中，西瓜仍双问答对。B34 记录 64 列，按索引去重只有 51 个单元。阻断后其中的响应可双向辨认 54 个物名，24 个仍有问法答错。**最强混杂**是相同英文词元本身也能配对 87/87。以上只能区分物名可辨与正确取色，未定位参数存储，间接通路仍可用。

## 3.1 P4439 · 读得出物名，还选不准瓜瓤

**材料。** P4438 的 112 个物名补充中英文对应词，人工暂列 13 个词面提示、11 个物义疑问和 2 个多色图案作校准。黄瓜含「黄」字，也移出主组。余下 86 个是已见开发物名。两种英语问法各换中英文物名，另加 7 个物名的 14 条部位／状态假设，共 400 题。标签来自原 CoDa 分组或人工假设，未独立确认译名或部位事实。仅测本地 Qwen3-14B CUDA BF16，未改权重。

**两个版本分开。** 第一版按 11 色组计，中文名两项净差为 12、17，低于预设至少 20 个。原样模型全词表首词双问命中中文名仅 2/86、英文名 3/86，且 3 层值向量对照剂量不合格。保留失败。第二版用 26 个校准物名评估 6 个句框，其中 3 个达到最低门，按预定排序取 2 个，改用全词表唯一首词落在目标英语颜色词组内，两问都对才计入。校正等幅对照，未增加独立物名。结果对句框敏感，不能合并或宣称独立复现。

| 第二版，分母均为 86 个 | 中文物名 | 英文物名 |
|---|---:|---:|
| 原始前向 / 原样重算 | 76 / 76 | 79 / 79 |
| 40 层均切断答前位置直接读物名 | 20 | 31 |
| 只为候选 8 头保留上述直连 | 75 | 76 |
| 只为同层错开 17 号的 8 头保留直连 | 14 | 34 |
| 仅切断候选 8 头的直连 / 仅切断对照 | 71 / 77 | 75 / 79 |

中文名切断后 58 个由对转错、2 个反向。58 个中有 52 个仍两问都答颜色词。另按同一批 58 个逐项核对，候选组恢复 52 个、对照 0 个。两种统计的 52 不能直接视为同一集合。英文名恢复 44/50，对照 3/50。保留所有间接路径和其余模型计算，候选为 B28 H6/8、B29 H14/10、B30 H5、B32 H9/7/11（从 0 编号）。选择性保留有效，单独删去损失小，未证唯一性。固定注意分母仅删物名 V 的第二版对照无明显差异。B34 的 51 单元有探索性作用。旧失色预测按颜色和词元数分层后，英文有信号、中文未稳定迁移。

**读出和编辑分开。** 第一版同色内跨物名语言且跨问法，八头四向都认对 77/83，物名处中层状态 80/83。第二版用每物一个英文例子学习八头线性读出。目标其余三问的最低响应高于其他所有整体问最高响应的有 85/86，加部位保护后为 80/86，固定阈值 0.5 通过 65/86。有对应部位的 5 个整体对象，对自身部位全部失守。加入部位例子训练后，14 条部位目标仅 3 条通过固定阈值。西瓜皮绿、瓤红各 4/4，籽黑 2/4。瓜瓤读出最低 0.004，同物其他问最高 0.282。单一阈值分不开。没有做过参数写入、重载或完整生成。

**可复用压力条件。** 73 个物名在原始及重算的四问上首词和色组全对，70 个能组成 405 个同色对。10 种新色共 4,050 个条件。筛选 `joint=true` 可取 327 对、1,024 个条件，在旧两问和新四问上各自都不能靠统一给新色加分单向通过。例子是西瓜和菠菜同为绿、目标蓝。`joint_fixed=true` 另要求两方都通过上述固定阈值，剩 55 个物名、232 对、733 个条件。两组都留，禁止只挑后者证明精确编辑。物名反复出现，不能当作独立样本。

## 3.2 P4440 · 西瓜换个问法，原来的读出还管用吗

**已归档旧场复算。** 在 P4439 每版的第一个英文例子上为 100 个问项拟合相同的线性读出，用另一版四问作测试，再反向重做。要求每个方向目标最小值均超过其他所有问项的最大值。八头整体通过 68/86，部位单向各 5/14 和 2/14，交集 0/14。固定阈值 0.5 时整体、部位均为零。仅对同名的其他问题，13 个有同名对照的部位能分开 3 个。西瓜瓤第一方向最弱 0.451，同物其他问最高 0.781。**失败限定在这套读出与样本，不能推断模型没有部位信息。** 与 P4439 同版训练和测试的数字不可混用。

**新采行为预览，未归档。** 本地 Qwen3-14B，248 问含 160 个外表／内部问题、80 个整体对照、8 个无物名对照。观察全词表唯一最高分首词，未测完整回答。用两种句框配两种部位说法，每套都交换物名与部位的顺序。第一套下，4 个校准名中的西瓜、猕猴桃及 7 个新增异色样例中的龙眼、山竹、Granny Smith 苹果、McIntosh 苹果两种排列都答对两处。后两者同属。另 6 个品种或色调不稳的例子、3 个内外同色的对照不进入干预。20 个物名中没有一个在两套题里都稳定通过。

| 西瓜的全词表首词 | 先物名后部位 | 先部位后物名 |
|---|---|---|
| 第一套 skin / flesh | 绿 / 红 | 绿 / 红 |
| 第二套 outer surface / edible interior | 首词不在色组 / 红 | 红 / 红 |

同一轮换了开头、部位短语和答前词，无法单独归因。第二套失败不能直接称作忘记颜色。典型色参照只适用于指定例子，西瓜另有其他瓤色。第一套上两个顺序都对仅用来选开发条件。[材料出处和限定](tests/gpt5/p4440_design.py)随题保存。首词能力、完整生成、部位可分、持久修改须分别验收。

## 3.3 P4441 · 写权重之前先检查单层能否区分

**理论判据，P4448 本地复算结果见第 10 节。** 假设要改变西瓜瓤，同时保护西瓜皮、猕猴桃果肉和猕猴桃皮。在同一问法、同一位置、同一矩阵上，若输入精确等于物名贡献加部位贡献，则西瓜瓤输入等于另外三处输入的前两者之和减去第三者。线性权重变化也满足这一等式。目标局部写入量为 1 时，三个保护项中至少有一个变化量达到 1/3。若保护项上限均为 0.1，目标最多为 0.3。近似相加时还要加上权重预算乘交互残差。这里的量指该矩阵在固定输入上的输出变化，不能换算成答案变化率。

**百万规模的必要条件。** 若同一线性位置必须能从同一基线分别选中百万个目标，每次其他任一对象的局部变化至多为该次目标的 1%，代表输入矩阵的秩至少为 9,901。严格零变化时至少为一百万。这个界不适用于仅要求最终答色保持、不同层分担或非线性选通的情形。它不估计 LLM 已有知识容量。引用公式请用 [P4442](research/gpt5/docs/AGI_GPT5_MEMO.md#L1341)，P4441 的分子被阶段号占位符替换，数值表与程序不受影响。

## 3.4 P4443 · 跨题保护的冻结规则与判据

以西瓜为例，在同一矩阵上分别选瓜瓤和瓜皮。沿用 P4441 的训练方向，在 P4440 的 248 问和 P4439 两版各 400 问上逐行核算。预定每个部位 12 条目标、1,036 条保护，含整瓜、瓜籽、另一个部位、菠菜与其他同色物体。旧题改用中文物名时回答仍为英语。旧题是重算路径，水果题是原始前向，分开列出。已曝光、答错过的行仍作几何约束，不能计作会答、会改的独立证据。

[规则](tests/gpt5/result/p4443/transfer.rule.json)按五个矩阵、两个部位、两种训练问法及合并拟合、联合与单列两种方法共 60 项。先看原剂量，次看仅用训练题缩小剂量。若所有目标中的最弱响应为 m，所有保护项中最大绝对响应为 h，要求目标 ≥1、保护 ≤0.1。若 m≤0 或 h>0.1m，同一非零方向无正倍数可行。还要检查权重预算。用全部题反推可行区间只作排除诊断。不能据此调参、改变 P4441 判决或声称已修改答案。每项还对照 19 个其他物名的四角差，保留最大正负原生坐标与抵消量。本地复算见第 10 节，仍待补审。

## 4. 接续顺序和停止条件

**P4440 的三个待验问题均未运行。** 待恢复后逐个按 §6.2 查重登记，先审实际模型、代码、运行环境和哈希。下列交叉与通路脚本保留为母版，若需运行优先采用第 7 节的同题新版。对同一批题只执行一版。

- [部位措辞和句框交叉方案](tests/gpt5/result/p4440/phrase.plan.json)配 [p4440_phrase.py](tests/gpt5/p4440_phrase.py)。仅补 168 条交叉题，与原 168 条外表／内部题合起来。用两种顺序下的双处答对数、是否答色和 11 色组赢家区分措辞效应与句框效应。若交互强，停止跨问法稳定性主张。
- [选择性复算入口](tests/gpt5/p4440_factor.py)只读已验回的原场，按工作目录名 `run-ha0p98yt` 登记 analysis_only。比较直接拟合联合标签、物名分数与留属部位分数的最小值及平均值。按每个目标最弱响应与最强非目标响应检查，单独报告绝对外溢。不得把外部读出当作模型自带的编辑器。
- [原有 24 条合格题的干预方案](tests/gpt5/result/p4440/route.plan.json)配 [p4440_path.py](tests/gpt5/p4440_path.py)。仅在原样复算通过时比较直读、中间位置、完全隔离、等宽无关词和两组同层错配头。只剩第一种问法，不能用这批数据确认措辞泛化。对照无效或物名不足，停止一般性主张。

**P4441 正式复核入口，本地已算完。** 在 P4440 母件验回后，与选择性分析配套使用 [局部写入方案](tests/gpt5/result/p4441/analysis.plan.json) 和 [复算入口](tests/gpt5/p4441_local.py)。仅分析已存原场，仅在查重审查后确需正式复核时用受控会话执行 `python tests/gpt5/p4441_local.py run`，入口重新查重并核对母件回执后才登记。若运行环境或方案哈希改变，单独升版。区分四问全用的可行性上界与用一种问法求解、另一种问法不调参的实测迁移。每层单独算，禁止把跨层八头拼接当作一个矩阵。通过也只能列为候选。

1. **检验能否分清同物的不同事实。** 将整体、部位、状态、物种或品种分别标注，先核对人类证据。冻结同色异物、同物异部位、同物不同成熟度、同部位异物、异词同义与同词异义的保护集。目标与保护项都要先过自然行为门。按别名连通分量和部位措辞留出，校准、确认各自独立。新材料中让相同部位措辞配不同颜色，加入仅部位、仅物名、等长无信息跨度和不同位置的对照。若只靠部位词就能答对，停止物体绑定主张。
2. **只追能解释损伤的计算。** 先用保留的全层物名末位与答前位置筛候选，缺部位位置或 Q/K/V 时仅在新材料补采。分开物名、部位、最近中继位的注意选择和 V/O 写入。比较八头、B34 单元、原生坐标和词面／嵌入基线，在新家族上先预测会错哪条，再等剂量消融与救援。加入多个独立同层匹配组，校验非目标分布。保留与切断不对称或换词失效时，不把候选称为唯一参数地址。
3. **取得稳定中介后再试持久改色。** 在同色双向条件中包含西瓜等失败样本。保护清单和容差先冻结，副本 A、B 独立编辑，重载后无钩子、无旧上下文、无外接名单。核对完整答案、同义改写、同物其他部位、邻居、第三色概率及相关非色损伤。分列原始与合格分母、单向与双向共同成功、失败类别。达到要求再按独立家族与功效扩至千、万、十万、百万，逐级报告来源、物义数、存储预算、行为覆盖和失败上限。

## 5. 最近原件和恢复入口

**P4444 在 11:47、11:53 复核原号仍为 HTTP 507。** 两份合并清单共 39 件，哈希复核通过。见[本地状态](tests/gpt5/result/p4444/status.json)、[单列检查](tests/gpt5/result/p4444/engineering/fixture.log)和[门控检查](tests/gpt5/result/p4444/engineering/gate.log)。无新受信中心回执、无真实激活分析或权重改写。参数判据与适用范围见第 6 节。

**P4443 在 11:35 和 11:43 只读检查仍为 HTTP 507。** [本地状态](tests/gpt5/result/p4443/blocked.json)记录可用和保留空间各约 0.25 GiB。归档服务初始化也要预留 1 MiB。两批待确认字节上限 533,650,732（约 509 MiB），建议中心归档卷另腾出至少 1 GiB，并核对并发预留。没有变更中心或降低保护线。

1. 本机 [恢复脚本](tests/gpt5/p4443_restore.py) 的 `prepare` 已校验两批字节并生成补充清单，原清单保留。恢复后用获准会话执行 `python tests/gpt5/p4443_restore.py submit --only p4440`，核对 [23 件清单](tests/gpt5/result/p4443/p4440-inventory.json)，含原先只列哈希的 14 件原场。再执行同命令改为 `--only p4439`，核对 [16 件清单](tests/gpt5/result/p4443/p4439-inventory.json)。按原 ID 处理，只能续原运行或按已知父哈希修订。若程序报父清单变化，核对服务器现有清单，勿覆盖。两次都要核对 manifest、server_verified、readback_verified 和文件哈希。旧通用重试入口只读最初清单，会遗漏原场或旧紧凑包。两批改用此处入口。
2. 复核回执后按第 4 节查重，先核对第 10 节的本地结果与补审方式，必要的正式复核只用原场。待 P4441 的 180 项完成且回执有效，再执行 [跨题入口](tests/gpt5/p4443_transfer.py) 的 `check`，绑定四个来源的实际清单和查重回执。核对匹配记录，确认无重复后用 `run --preflight-id <已复核编号>`。本地预览不生成新运行号，不能作为中心回执。18 项[隔离检查](tests/gpt5/result/p4443/engineering/fixture.log)只验程序。

- P4441 在 2026-12-18 11:22–11:28 复核时，母件只读查询与新增 CPU 查重仍报 HTTP 507。[本地阻塞记录](tests/gpt5/result/p4441/blocked.json)不代替中心回执。未注册新运行，未动 GPU、权重或原场。仅完成数学推导和 [14 项离线工程检查](tests/gpt5/result/p4441/engineering/bounds.log)。恢复后仍先处理下述 P4440 原号。

- [P4440 跨版本结果](tests/gpt5/result/p4440/cross/conclusion.json) · `p4440-cross-1797613580310444600`。逐例文件无损压缩，按原 ID 补交。[回执](tests/gpt5/result/p4440/cross/server-receipt.json)已读回，科学状态 unreviewed。
- [P4440 行为结果](tests/gpt5/result/routine-work/run-ha0p98yt/conclusion.json) · `routine-run-ha0p98yt-1797613840603485300`。[本地核验](tests/gpt5/result/p4440/local-check.json)包括全部题号、9 个提交文件的哈希及 14 个原场文件的核验记录。原场在运行目录，保持原状。上传中断后两次同号重试及[后续查重](tests/gpt5/result/p4440/preflight-507.json)均遇 HTTP 507。新 GPU 补测启动也被自动审批拦下。沿用上面的 23 件清单，保留原场，不重采。
- 已冻结方案索引见第 4 节。所有新运行都须取得有效查重回执。只准备了脚本和题目，不代表有运行号。保持本轮工作树变化，勿清理待传原件。

### P4439

九项 P4439 研究均已执行，以下各目录保留查重和技术读回回执，科学状态均为 `unreviewed`。第二版中心保存首词、头与单元、对照剂量等复算数组和原场哈希，原生全层文件在本地。**第一版主组仅部分归档。** 中心报 HTTP 507。原 ID 已读回核心包、前 16 份层状态和紧凑观测，另 5 个文件共 207,287,032 字节完整留在本机。空间恢复后按 [pending.json](tests/gpt5/result/p4439/pending.json) 核对父清单，用上面的 16 件合并清单按原 ID 修订，保留第一版紧凑观测、索引和原件。不要重跑或清除该目录。

| P4439 入口 | 运行 ID 与本地结果 |
|---|---|
| [双语物名](tests/gpt5/result/p4439/material/names.json) | [p4439-material-1797611908604503100](tests/gpt5/result/p4439/material/conclusion.json) |
| 第一版校准 | [routine-run-96z8jiq9-1797612130232854200](tests/gpt5/result/routine-work/run-96z8jiq9/conclusion.json) |
| 第一版主组，部分归档 | [routine-run-7be320jc-1797612291516226400](tests/gpt5/result/routine-work/run-7be320jc/conclusion.json) |
| 跨名称匹配 | [p4439-audit-1797612520199912000](tests/gpt5/result/p4439/audit/conclusion.json) |
| 第一版线性读出 | [p4439-selector-1797612536052267600](tests/gpt5/result/p4439/selector/conclusion.json) |
| 第二版句框校准 | [routine-run-ms7le8ux-1797612631663113400](tests/gpt5/result/routine-work/run-ms7le8ux/conclusion.json) |
| 第二版主组 | [routine-run-migp4u9w-1797612734566782800](tests/gpt5/result/routine-work/run-migp4u9w/conclusion.json) |
| [西瓜及其他反例](tests/gpt5/result/p4439/bounds/profile.json) | [p4439-bounds-1797612870937412800](tests/gpt5/result/p4439/bounds/conclusion.json) |
| 双向保护条件与错误类型 | [p4439-guards-1797612979124376500](tests/gpt5/result/p4439/guards/conclusion.json) |

### P4438 复用原件

P4438 未运行模型，未动权重。全部为已暴露材料的技术导入或 CPU 复算。下列本地目录均保留协议、日志、结果及中心回执，已读回，科学状态仍为 `unreviewed`。按运行 ID 查重，上传问题按原 ID 续传。

| 内容 | 运行 ID 与本地结果 |
|---|---|
| GLM 旧档，连同 P4429 的 [P4413 父件](tests/gpt5/result/routine-work/run-0jj51apu/server-receipt.json) | [routine-run-kudjd6hp-1797610101112865000](tests/gpt5/result/routine-work/run-kudjd6hp/server-receipt.json) |
| 共同色序、全向量与其他颜色 | [p4438-review-1797610224974594700](tests/gpt5/result/p4438/review/conclusion.json) |
| 精确末态复核 | [p4438-stable-1797610349503161400](tests/gpt5/result/p4438/sensitivity/conclusion.json) |
| Qwen P3771 已曝光基线 | [routine-run-zun81ecs-1796475047209346000](tests/gpt5/result/routine-work/run-zun81ecs/server-receipt.json) |
| 双问开发库与保护条件 | [p4438-guards-1797610431318366100](tests/gpt5/result/p4438/guards/conclusion.json) |
| 身份与单元匹配 | [p4438-identity-1797610689339436400](tests/gpt5/result/p4438/identity/conclusion.json) |
| 同物交集与去重 | [p4438-paired-1797610741394687700](tests/gpt5/result/p4438/paired/conclusion.json) |

## 6. P4444 · 按首词判决区分两类参数

**仅数学推导和隔离核验。** 设西瓜与菠菜的原首选词元都为同一个“绿”，要求分别单独改为同一个“蓝”，其余对象原词元仍唯一获胜。在末层无偏置读出、未共享权重和实数算术下，只改 B39 下投影的一列时，该列只能单选「单元输出除以原绿蓝未归一分差」的正向或负向极端。两对象复用同列做反向保护，各组问法必须同号、两组异号。每列至多两个对象，本机 Qwen3-14B 的 17,408 列对应 34,816 的**条件上限**。不能外推到已有知识容量、混合词元、上投影或多列。P4439 的组分数不满足同词元条件。用[严格区间判据](tests/gpt5/p4444_column.py)须另验全词表、BF16 和完整行为。

**新增判断依据。** 只改上投影单个权重的效应取决于门值与该输入坐标的乘积，再乘下投影对应列。给定两个无冲突的独热地址，[门控算例](tests/gpt5/test_p4444_gate.py)可用 1,000 × 1,000 个权重逐项保存八色，单独改一项而保留其他门后输出。该构造直接假定地址，未解释真实问法如何生成地址。八色分配、位宽和 1/14 容差都限定在算例内。百万个地址不等于百万个实测物义。

**复用顺序不变。** 先完成第 5 节的原号恢复与既定复算。只有完成行为校准和上游定位后，才考虑实际参数干预。P4439 第二版本地 read.npz 有 b39 单元乘积和 final 末态，紧凑包不含 b39。两组不同的门值和上投影值可能产生相同乘积。先查同次门值和实际输入能否还原，不能用乘积冒充。没有新增 GPU 排队。

## 7. P4445 · 末态能否反推出精确改色所需的输入

**进度和证据范围。** 2026-12-18 12:06 只读复核仍报 HTTP 507，余量与保留线都显示 0.25 GiB。[状态与哈希](tests/gpt5/result/p4445/status.json)记录两批 39 件本地文件复核通过，仍有 533,650,732 字节待确认。第 5 节恢复入口不变。无新查重号或运行号，未分析真实激活、启动 GPU 或修改模型。下列结果来自算术与 [15 项隔离检查](tests/gpt5/result/p4445/engineering/fixture.log)。

**不直接相减。** 举例让瓜皮和菠菜原来都答绿。二维固定权重算例中，门后乘积与末态完全相同，输入第二坐标却可为正负 1/1024。同改一个上投影权重，前者变蓝，后者更偏绿。已知写入与末态第二坐标都为 1，BF16 下有 30,337 个不同的残差值与之相容。该算例计入归一化后有 25,167 个不同输入。计数不表示真实模型出现歧义的概率。不能把 P4439 的 sham 乘积和末态相减当作上投影输入，也不能据此断言具体样本必有多解。

**旧数据复用标准。** 若能核实同次、同精度的写入值，可用[逐坐标反查](tests/gpt5/p4445_inverse.py)。空集先排查边界或内核，每维唯一还要重放归一化和门控，多解时结合上游约束或直接记录检验。只要所有可行解给出相同判决，仍可保留该判决。P4439 自然前向和重算支路分开，严禁跨支路拼接。先利用已存量完成第 5 节两轮 CPU 复算，勿为本例重采 P4439。

**待测新版。** [准备入口](tests/gpt5/p4445_prepare.py)只校验原方案、题目和脚本并冻结协议。真实运行须用 [GPT5 日常运行器](tests/gpt5/run_routine_test.py) 传入 [共同采集脚本](tests/gpt5/p4445_capture.py)，参数为空。各版协议和题面须成对使用，先查重并核对 P4440 完整回执。沿用 Qwen3-14B，单任务 45 分钟、4 GiB 磁盘预算，串行执行。没有自动排队。

| 新协议与原题面 | 采集增量 | 停止条件 |
|---|---|---|
| [phrase 协议](tests/gpt5/result/p4445/phrase.plan.json) · [原题](tests/gpt5/result/p4440/phrase.questions.json) | 168 条缺格，新增 31,361,232 字节原始数值 | B34 选定单元乘积、B39 答前残差与同次母版记录任一位不符，停止解释 |
| [route 协议](tests/gpt5/result/p4445/route.plan.json) · [原题](tests/gpt5/result/p4440/route.questions.json) | 原 24 题 × 17 条件，新增 76,162,992 字节原始数值 | 原样与重复的七项数据不一致，或第 4 节的隔离对照无效，停止通路推断 |

两版均在答前末位置记录 B34 原 51 个单元与 B39 全部 17,408 个单元的门值、上投影和乘积，另记两个块的归一化前后输入、写入与输出。乘积和残差相加都要逐位复核。题目、样本归属与主判据不变。新增量不含原文件、索引和压缩开销。两份方案均沿用暴露材料，缺独立确认和跨模型证据。新增字段只支持定位和提出后续检验，不能计为已找到单物体参数。

## 8. P4446 · 改西瓜瓤时也要保护整瓜

**只完成数学推导和无模型检查。** [本地记录](tests/gpt5/result/p4446/status.json)列出 39 件原件核对状态和两次 HTTP 507 复查。没有实际激活复算、模型前向或参数改动。P4441、P4443 仍按第 5 节恢复，勿将本节算法当成该两项的新增验收门槛。

**同一位置的保护下限。** 若同句框、同语序下，整瓜输入恰为瓜皮和瓤输入的加权平均，分别独立尝试只改皮、只改瓤，至少一个方向会让另一部位或整体的局部写入变化量达到该次目标变化量的 1/3。这里允许两次选不同参数，但限制在同一个固定输入的线性位置。近似平均时，[整体保护判据](tests/gpt5/p4446_whole.py)可逐坐标检查全部混合权重，给出一个可核对的严格排除上界。未找到上界仍可用原有线性规划判断。不能由此推出生成损伤率或断定模型以平均值存色。

**单参数筛选。** 在固定门值和归一化输入下，单改上投影一个权重的局部响应正比于两者对应坐标的乘积。要求各目标问法同号且所有保护项绝对量小于最弱目标时，一个参数最多服务一个互为保护的目标组。[分块筛选](tests/gpt5/p4446_scalar.py)同时统计所有组，另有独立复核函数锁定同一剂量。与 P4444 的首词翻转界及 P4441 的预算 16 分开。参考[穷举检查](tests/gpt5/result/p4446/engineering/fixture.log)、[整体判据检查](tests/gpt5/result/p4446/engineering/whole.log)和[构造矩阵尺寸检查](tests/gpt5/result/p4446/engineering/width.log)。

**防止缺测被算成通过。** P4440 在 20 个物名 × 2 套问法 × 2 个顺序上已有 80 个皮、瓤、整体三元组，原生输入可供五个受检矩阵按各自同一训练尺度配对。先完成原定复算。若需要解释失败，另按 §6.2 查重登记并复用这些行，分开报告仅皮瓤、再加整体、再加异物的约束。P4445 的[交叉补格和通路选题](tests/gpt5/p4440_prepare_path.py#L49)均排除了整体题，且原 248 问未保存匹配的 B39 门值与输入。不能跨矩阵、跨支路拼接成完整对照。旧题足以诊断时不加采。若上投影候选确有保留价值，再单独冻结最小匹配整体对照，原版协议不改。

## 9. P4447 · 先验证题目能否识别绑定，再定位哪组保护要求冲突

**12:29 原号回执仍为 HTTP 507。** 当前仅有[本地状态](tests/gpt5/result/p4447/status.json)、代码审查、推导和隔离检查。没有新增真实结果。中心恢复前保留 39 件原件和原计划，不启动其它合成研究替代真实复算。

**两处评分限制。** [P4440 题面](tests/gpt5/p4440_design.py#L240)把 80 条整体、8 条匿名题的 gold 均设为 −1。可比较编辑前后原词是否保留、分数和局部响应漂移。没有人工标签就不能认定答对。P4439 的同色配对和 P4440 的整体问题分开。[旧 whole_only](tests/gpt5/p4440_order.py#L206)把整体答案重复给皮和瓤。两色不同必得零，不能据此排除物体分与部位分相加的规则。原双问命中计数不受此限制影响。

**行为对照。** 对同一问法及语序、每个物义一对严格颜色赢家，若所有答案可由物体色分加共享部位色分得到，皮色相对瓤色必须服从同一排序。绿皮红瓤和红皮绿瓤不能同时输出，三色环也能排除这类加法。用[精确上限](tests/gpt5/p4447_additive.py)分别对人类参照和原模型赢家检查。先判材料有没有区分力，另报缺答、并列和同色项。对同一已知集合拟合到上限不算迁移。此项已在第 15 节用真实保存数据完成本地复核。若材料没有颜色环，优先补有独立来源且口径一致的反向或循环组合，不扩大同向重复样本。

**参数对照。** [冻结规则](tests/gpt5/result/p4447/guards.rule.json)和[入口](tests/gpt5/p4447_guard_plan.py)只处理几何。先恢复原件并完成 P4441、P4443，再按需要执行 `python tests/gpt5/p4447_guard_plan.py check`。核对查重回执、来源与匹配后执行 `run --preflight-id <已复核编号>`。每个矩阵沿用 P4441 合并四问的尺度和全保护证明，四组约束为另一部位 4 行、整体 4 行、其他具名物体 228 行及匿名 8 行。比较所有 16 个组合。只有严格排除且删任意一组即有可行解时才列为最小冲突。允许存在多个最小冲突。无保护即失败另列。60 个目标与位置组合、960 种约束、800 个三元组方向是待分析数量。只得到[隔离检查](tests/gpt5/result/p4447/engineering/fixture.log)和[加法检查](tests/gpt5/result/p4447/engineering/additive.log)，无参数改写或因果结论。

## 10. P4448 · 西瓜有物名和部位的交互，但五个位置都未达到跨问法写入要求

**本地待补审。** 用户仅对 P4441 与 P4443 共 240 项冻结 CPU 复算作本次例外。P4440 原号 12:37 回执查询仍为 HTTP 507。没有中心查重号、新运行号、复现或科学登记。[本地状态](tests/gpt5/result/p4448/status.json) · [来源与指纹](tests/gpt5/result/p4448/pending/inputs.json) · [两批结果索引](tests/gpt5/result/p4448/pending/local-index.json) · [逐位置和逐方向汇总](tests/gpt5/result/p4448/summary.json)。用 `python -B -X utf8 tests/gpt5/p4448_report.py` 只读核验已有汇总。不要再运行一次性复算入口。未启动模型，没有测试实际改色。

**局部选择。** Qwen3-14B 答前末位，B28、B29、B30、B32 各自的 O 投影选列与 B34 down 的 51 列分别求解。统一训练尺度，系数绝对值之和至多 16，目标最小响应至少 1，保护最大绝对值至多 0.1。六物名两部位五处合并问法 60/60 项上界均低于 1，最高 0.47689。西瓜皮最高 0.32847，瓤最高 0.28243。B28 皮的可行下界也约为 0.32847，超过严格物名项加部位项所允许的 0.3。选定输入含有交互，不足以说明是颜色知识，也不排除最终色分相加。单套问法训练只有 1/120 达标，跨到另一套 0/120，单列训练和迁移均为零。详见[原区间](tests/gpt5/result/p4448/pending/p4441/case_results.jsonl.gz)与[证明系数](tests/gpt5/result/p4448/pending/p4441/witnesses.npz)。

**最有用的反例是 B28 西瓜皮 b28_0_0_joint。** 训练时两题最弱响应 1.09401，保护 0/122 越界。换成含 outer surface 的另一套问法，最弱只有 0.18062，整瓜漂移 0.20015，保护 19/122 越界。放大到至少约 5.537 倍才能选中最弱瓜皮，整瓜只容许约 0.500 倍。外部 v1 最大漂移落在瓜瓤，原值 −0.89479。两套外部题的物名语言、问法和计算边界都要另列，不能归因于某个词。每个方向检验 12 条目标、1,036 条保护，60 个既定方向没有一个可用正倍数满足全部要求。[方向及四角](tests/gpt5/result/p4448/pending/p4443/directions.jsonl.gz) · [逐题值](tests/gpt5/result/p4448/pending/p4443/case_results.jsonl.gz)。不能把这些值解释成改色率、答错数或修改后的输出。停止本批方向调幅与相同列重试。

**接续顺序。** 先按第 5 节验回两批原件，做查重和补审，明确披露例外与同一批已见材料。若中心不支持接收此前未登记的计算，按协议重新登记同版复核，核对原区间判定、方向和逐行结果，保留差异。禁止倒填回执。第 9 节的保护冲突定位已在 P4450 完成本地复算，正式复核仍需验回母件。无保护已失败就先查预算和输入幅度。某项漂移最大不足以证明该组约束是根因。另验材料是否区分最终色分加法，再决定是否需要第 7 节的 168 条交叉补题。只追踪能在留出中预测上述失败的原生计算。未验证其他列、多处协同、上游门控、持久改色或百万容量。

## 11. P4449 · 先判别哪些保护要求足以造成失败

**P4449 当时原件未齐，P4447 后续预览见第 12 节。** [状态与断点](tests/gpt5/result/p4449/status.json) · [P4441 查重](tests/gpt5/result/p4441/check-1797619704476609400.json) · [预传记录](tests/gpt5/result/p4449/objects.json)。12:47 后普通查询部分恢复。P4440 原号仍 running，P4439 仍是先前已验证的部分清单。两次续传分别在 pilot_states_00.npz 和 states_16.npz 遇 507。中心报告可用约 0.26 GiB，保留线 0.25 GiB。P4440 的 pilot_native.npz 和 panel_native.npz 已由原协议接收，不代表整批验回。P4441 查重获得 50 条登记匹配，返回记录中 0 条同分析键、1 条同采集键。该回执不能用于 P4447，也没有新运行号。仍按第 5 节两份完整清单同号续传并重查，别再采集旧题。

**判断要分三步。** 以只改瓜皮为例。只保护瓤能做到、再加整瓜做不到，符合 P4447 的原假设。另看只保护整瓜是否可行，区分整瓜单独排除和两项组合才排除。最后看全部要求中仅释放整瓜能否恢复。这要求整瓜存在于每个最小冲突中，完整判定前不能由漂移最大推出。放宽要求只供诊断。正式运行取得真实回执后，用 [核验程序](tests/gpt5/p4449_guard_review.py)检查各组合、全部最小冲突与最小释放方案。运行命令为 `python tests/gpt5/p4449_guard_review.py`。未决单列，不把传播上界视为实际最优值。

**已知上界的数学含义。** 沿用 P4448 待补审边界，仍要求四道目标局部响应至少为 1。在五个矩阵各自选定列和原尺度下，即使重选方向，保护仍限 0.1 时系数预算须从 16 提至瓜皮大于 48、瓤大于 56。另一种情况是固定预算 16，此时至少一个保护项的绝对值必须分别大于 0.30 或 0.35。这些是必要条件，不能据此调整验收门槛。若候选在原预算线性项上增加同单位的逐题修正，最大修正绝对值须分别大于 2/13 或 5/27。详见[推导](research/gpt5/docs/AGI_GPT5_MEMO.md#L1684)和[代数检查](tests/gpt5/result/p4449/engineering/limits.log)。本轮只做了[隔离工程核验](tests/gpt5/result/p4449/engineering/logic.log)、推导和原件恢复工作。无新激活分析，未运行模型或修改权重。

## 12. P4450 · 西瓜部位选择为什么会误伤其他响应

**已做，勿另起同题。** 按用户对上轮问题的肯定回复，一次性复算 P4447 的冻结方案。[独立查重回执](tests/gpt5/result/p4450/preflight.json)仅对本地母件标注版有效，返回 50 条登记记录中一条同采集、零条同分析键。P4440 同号续传 12:55 仍为 HTTP 507。没有中心运行号，尚未补审或独立复现。原件和正式恢复见第 5、11 节。[状态](tests/gpt5/result/p4450/status.json) · [全部 60 项及各 16 个保护组合](tests/gpt5/result/p4450/summary.json) · [证明索引](tests/gpt5/result/p4450/pending/local-index.json) · [整数复核](tests/gpt5/result/p4450/verification.json)。只读复查已有汇总可用 `python tests/gpt5/p4450_guard_local.py audit`。不要再次调用 local 或拿预览当正式父件。

**优先引用的例子。** Qwen3-14B 答前，B29 H14、H10 的 256 个 O 投影输入列，合并两种问法和两种顺序，系数绝对值之和至多 16，保护绝对偏移至多 0.1，目标最弱响应至少 1。选择瓜瓤时，仅保瓜皮得 1.31366，仅保其他具名条目及匿名 236 行得 2.64595，仅保整瓜 4 行就降到 0.76083。即使不保整瓜，保瓜皮加其他具名条目也只有 0.36963，瓜皮加匿名为 0.43837。全保只有 0.28243。每个组合允许重选系数。选皮有相同三个最小冲突。B29 是西瓜唯一能单独保住另一部位的位置。无保护 10/10 可行，只保 236 行 8/10，只保整瓜 0/10。

**不能推广为所有物体。** 六个条目两部位五处的 60 项中，无保护 58 项可行，仅保同物另一部位 12 项，仅保整体 3 项，同时保护两者仅 1 项，即 B29 McIntosh 苹果内部。其余 236 行独立保护有 36 项可行。全保护、仅取消任意一组均无可行项。三行充分排除 342/800，未命中不构成可行证明。960 组中的 539 个传播上界只用于排除，不作最优值。整体与匿名无颜色真值。这些是已见输入上的局部算术结果，未编辑模型。

**P4450 当时的计划，P4452 已在本地完成。** 按原号恢复并补审后，对[下一轮规则](tests/gpt5/result/p4450/split.rule.json)另行查重登记。比较原始有符号写入、单路负值截断、两路各截断后取较小响应。两路分别保护同物的另外两组、其他条目和匿名，总预算合计 16。若单路截断也可行，不能把改善归给两路分工。两路失败只排除这一固定分工。必须保留截断前负漂移、参数数量与保护失败。现有[求解器](tests/gpt5/p4450_split.py)只通过[构造检查](tests/gpt5/result/p4450/engineering/split.log)，当时没有跑真实输入。继续把外部选择、原模型计算、重载后编辑与百万规模分开。

## 13. P4451 · 截断后为零，已有信号仍可能变化

**P4451 当时仅完成查重。真实数据比较见第 14 节。** [受信中心回执](tests/gpt5/result/p4451/check-1797620923349196300.json)对应[比较方案](tests/gpt5/result/p4451/comparison.plan.json)。50 条登记匹配中相同分析键 0 条，同采集 1 条即 P4440。13:05、13:09 续传 pilot_states_00.npz 仍遇 HTTP 507。母件验回状态见[本轮记录](tests/gpt5/result/p4451/status.json)。归档恢复和补审见第 5、11、12 节，保留已有 248 题和全部证明。按有效期重新查重并核对已有同版工作。正式入口为 `python tests/gpt5/p4451_compare.py check` 和 `python tests/gpt5/p4451_compare.py run --preflight-id <已复核编号>`，使用受控会话。缺 P4441 或 P4447 正式回执时会在领号前停止。P4450 一次性例外已使用。新增离线复算须有单独许可。

**比较口径。** 固定第 12 节的四道目标和 244 行保护，复用原有符号证明，新增单路截断和两路固定分工各 60 项，总系数预算各 16。[逐行核验](tests/gpt5/p4451_scores.py)保存各路原始响应、取小值、最终输出、负向越界、系数个数和范数。B29 瓜皮、瓤两方向都须双路有解且单路上界严格小于 1 才记共同优势。单路截断可行就不能归功给两路。主方向由已见材料选出，未作盲测。[8 项隔离检查的比较部分](tests/gpt5/result/p4451/engineering/compare.log)与[代数部分](tests/gpt5/result/p4451/engineering/gate_change.log)均通过。P4451 当时无真实比较数据。

**关键推论。** 沿用待补审上界，若 B29 单路截断选瓜瓤成功，至少一道保护题的原始响应低于 −0.353。若两路分工成功，同物一路至少一道整瓜题低于 −0.131。数值均属局部响应。设整瓜初值为 1，变化 −0.4，直接截断变化得到零，实际截断前后从 1 到 0.6。检查已有通道时须核对初值和新旧输出差。新加一条原输出为零的支路另作说明。[判据程序](tests/gpt5/p4451_gate_change.py)只描述假设的取小和截断函数，不能当作 Qwen 已有计算机制。

## 14. P4452 · 只选瓜瓤，三道整瓜题已足以排除原分工

**当地时间 2026-12-18 16:36。** 按用户指令，本次跳过中心归档。复用第 13 节原查重回执和同一冻结方案，核验输入、脚本和证明后完成本地 CPU 复算，无新采集、GPU 或改权。原号与中心状态未动。保留[本地状态](tests/gpt5/result/p4452/status.json)、[复算索引](tests/gpt5/result/p4452/pending/local-index.json)、[60 组表格](tests/gpt5/result/p4452/comparison.csv)、[精确界和题号](tests/gpt5/result/p4452/summary.json)与[数学推导](research/gpt5/docs/AGI_GPT5_MEMO.md#L1905)。只核验现有结果用 `python -B -X utf8 tests/gpt5/p4452_report.py verify`，不要重复启动 local。仅同机复核，均为已见开发材料，不能代替独立确认。

**比较已结案。** 复用 60 组原有符号基线，新增单路截断与固定双路各 60 项。每项 4 目标、244 保护，目标最低 1，保护上限 0.1，总系数绝对值上限 16。读回 14,880 行三种输出与证明。双路在 51 组提高、9 组下降，三类方法各 60 组均被严格排除。B29 选瓤上界依次约 0.28243、0.59683、0.64451，选皮约 0.31154、0.67365、0.72627。选瓤双路候选有 107/244 行在取小后截断前低于 −0.1，选皮为 164/244。这些是局部分数，非受损事实计数。

**可复用的反例。** B29 H14、H10 的 256 个 O 投影输入列共用除数 8。选瓤时只用 0:0:NP:2、0:1:NP:2、0:1:PN:2 三道整瓜保护，第一路独享全部预算，上界仍约 0.76083。选皮时用 0:1:NP:2、0:1:PN:1、0:1:PN:2 两整一瓤，上界约 0.89837。三行足够，未证最少。两路按原分工的合计必要预算分别至少约 26.343、22.975，未调整预算。该推论直接来自已保存的乘子，不排除重分工、其他位置或原模型非线性。

**P4452 当时的下一步与停止条件。** 颜色排序已在第 15 节完成。原问题是区分物体与部位简单相加和必须依赖具体组合的回答。按原题同框同序、原模型和参照分开核算。缺区分力时不扩大同向样本。参数侧先查原件是否保留相同位置和单位的候选列。沿用当前分工且仅给第一路扩列时，用[筛选程序](tests/gpt5/p4452_screen.py)和[精确阈值](tests/gpt5/result/p4452/engineering/checks.json)，任意多列的最大加权差绝对值仍低于选皮约 0.06404、选瓤约 0.06565 的相应门槛便停止。超过门槛也要重验全保护，禁止以三道题替代验收。门值、上投影和真实输入缺失时不从乘积反推。新数据分析另行查重。未验证同色异物双向编辑、重载、未见问法或百万容量。

## 15. P4453 · 西瓜和龙眼的红白分差与 B34 候选单元

**2026-12-18 17:04，本地复算已完成。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L1970) · [80 对明细](tests/gpt5/result/p4453/pairs.csv) · [分组比较](tests/gpt5/result/p4453/summary.csv) · [逐层差异](tests/gpt5/result/p4453/field.csv) · [分解表](tests/gpt5/result/p4453/path.csv) · [单元明细](tests/gpt5/result/p4453_b34/local/units.csv)。依次查重[排序](tests/gpt5/result/p4453/preflight.json)、[前两名](tests/gpt5/result/p4453/tokens/preflight.json)、[末层](tests/gpt5/result/p4453/readout/preflight.json)、[逐参数](tests/gpt5/result/p4453_b34/preflight.json)，每项均无同分析键、同采集为 P4440。按用户指令跳过中心归档，未登记、未上传。未重跑 Transformer 块。CUDA 只用原 BF16 末层归一化和输出权重，248 行原存 16 个数逐位相等。共享显存计数缺失。

**避免混淆三种结论。** 各固定问法和次序下，按物体自由设分再加共享部位分，可以同时构造所有 20 个参考色对，也可以另行构造所有 20 个模型色组赢家。第二套实际两处首词均答对为 0/20。赢家不能排除加法。只用前两名时 7 个主要对象缺少反证，补回 48 个未合并词元的分数后，主要组四条件的同词元数物名上均能排除分数精确相加。按不同对象的皮减瓤、红减白交叉核算，西瓜对龙眼第一套两种顺序为 −29 和 −24.125，第二套为 −1.40625 和 +0.03125，最后一个与数值余项同量级。对象对均已用于发现。不能声称跨问法稳定。

**原生候选与反例。** 固定共同归一化尺度，第一套西瓜与龙眼、麦金托什苹果与 Albion 草莓的红白交互中，B34 整块增量绝对值均为最大。第二套先部位时换到 B39。B34 原存 51 列来自 P3771 两组去重，9998 曾同时入选。在 8 个条件中它在这 51 个单元里绝对投影贡献均排首位。第一套先物名，西瓜对龙眼整块约 −16.90，51 列合计 −15.75，9998 约 −11.53，单个参数 [4450,9998] 约 −0.082。未测同层剩余 17,357 个输入。投影存在抵消，不能推出因果或单条编辑。B29 只有原 256 列，不能直接扩列解决第 14 节冲突。

**P4453 复查和原计划进展。** 先读[本地索引](tests/gpt5/result/p4453/status.json)和[最终核验](tests/gpt5/result/p4453_b34/verification.json)。用 `python -B -X utf8 tests/gpt5/p4453_verify.py` 恢复 JSON 数字键并逐值核验，不要用冻结版 p4453_local.py verify。核查逐参数可运行 `python -B -X utf8 tests/gpt5/p4453/review.py`。旧 20 名全已见，不再报告盲测。第 16 节已执行实际关闭、等幅对照、假操作、恢复和门值及上投影互换。新属留出和物体定位仍待做。

## 16. P4454 · B34 单元 9998 的局部因果作用与白色果肉反例

**2026-12-18 18:16，本机 Qwen3-14B。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L2053) · [本地索引](tests/gpt5/result/p4454/status.json) · [主判](tests/gpt5/result/p4454/local/conclusion.json) · [补试](tests/gpt5/result/p4454/follow/local/conclusion.json) · [逐题](tests/gpt5/result/p4454/responses.csv) · [分组](tests/gpt5/result/p4454/effects.csv)。两次只做[主试查重](tests/gpt5/result/p4454/preflight.json)和[补试查重](tests/gpt5/result/p4454/follow/preflight.json)，各无同采集、同分析键，按用户要求跳过中心归档，未登记或上传。原模型 CUDA 串行运行，两份索引均核验通过，共享显存读数不可用。同机复算，未独立复现。

**哪些判定已经结束。** 旧 248 题加原冻交叉组合 168 题，20 名 19 属全已见。26 个主条件、11 个补试条件含基线与关闭两次复跑。只改变提示末位 B34 MLP 内部值并真实执行下游，未改权重。主判使用指令 0 的 skin/flesh、两个对象对和两种次序。关 9998 后西瓜对龙眼的红白交互减弱 23.71%/24.61%，麦金托什苹果对 Albion 草莓为 35.20%/38.32%。16 道主问题原首词全对且关闭后不变，西瓜对龙眼的变化主要来自龙眼肉。原案要求四项均达 25%，仅过 2 项，剂量过 3 项，51 个中仅恢复 9998 过 4 项。旧 51 个外的自然关闭对照合幅 0/8，要求至少 4/8。等幅方向的结果不能补过。全层按自然写入幅度筛选仅另有 7339、15287 合幅，补试胜两者且能在关三者后单独救回分差均 4/4。原案维持失败。[分差](tests/gpt5/result/p4454/contrasts.csv) · [按题拆分和分支互换](tests/gpt5/result/p4454/follow_contrasts.csv)

**最值得复核的线索，事后分组。** 全部 320 道具名部位首词对 135 → 116，失 25 得 6。指令 0 合并两种部位用词，原对的内部白色题失 20/33（7 个物名，17 道改为别色、1 并列、2 非颜色），其他内部色失 0/37。三者全关另失 21/33，其中单留 9998 恢复 21/21，单留 7339 或 15287 恢复 1/21 或 2/21。单留 9998 对其他内部色却只保留 30/37。指令 1 内部白原对 0/40，无法判断保留。整体 80、匿名 16 各有 4 道在单关时首位或并列变化，不能计成改错。[内部色分母](tests/gpt5/result/p4454/inner.csv) · [青苹果原分数](tests/gpt5/result/p4454/apple.csv)。Granny Smith 问 flesh 时关单元使白肉变绿，问 edible interior 时仍白。皮、肉两题只互换 9998 的上投影值，指令 0 的四个配对都变成白皮绿肉，单换门值均维持绿皮白肉。两题反向翻转排除固定输出偏置，但互换使用供体激活，不能证明单条事实存址或持久编辑。320 题的红白分差到双换的均方根距离，单换上投影 1.080，单换门 5.494。

**P4454 恢复与接续。** 运行 `python -B -X utf8 tests/gpt5/p4454_examples.py` 可从两个本地索引读回核验和复算所有表，无需模型。保留[主试文件清单](tests/gpt5/result/p4454/local/index.json)、[补试清单](tests/gpt5/result/p4454/follow/local/index.json)与[举例校验](tests/gpt5/result/p4454/examples.json)。已有 B34 前 416×64 全位置、B34/B39 原生门值、上投影和乘积、168 题交叉全层以及各条件六处下游末位状态，勿重采。上投影与新物名干预见第 17 节。按真实色标和属隔离的交叉验证仍待做。

## 17. P4455 · 白色首词的共享作用和 B33 单元 3503 的作用范围

**2026-12-18 18:38，Qwen3-14B 本机完成。** [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L2114) · [总核验与回执](tests/gpt5/result/p4455/verification.json) · [干预合并表](tests/gpt5/result/p4455/comparison.csv) · [验证题原分数和候选路径](tests/gpt5/result/p4455/panel2/local/cases.csv) · [含发现组的逐题答案](tests/gpt5/result/p4455/panel2/answers.csv)。按用户要求跳过中心归档。五次查重各 50 个登记、14 个历史匹配，无同分析键。未登记上传，非独立节点复现。原样、关闭、恢复、交换及自然对照的计算与判定分开保存。

**旧题定位已经完成。** [复算](tests/gpt5/result/p4455/revised/local/conclusion.json)逐项核对 416 题的 B34 上投影行与实际输入，容差内 416/416、按 BF16 舍入相同 414/416。青苹果皮肉差为 7.906，按共同尺度进入 B34 前已有 7.930，B34 注意力后增量仅 0.091。去除每种问法共有的皮肉差，旧第一套 B33 的协方差份额 67.41%，第二套 23.86%，不可当因果份额。按属重选 128 个原生坐标未达到原幅度预测要求。[逐坐标](tests/gpt5/result/p4455/revised/local/coordinates.csv) · [逐层](tests/gpt5/result/p4455/revised/local/cases.csv)。首次 CSV 列名冲突已修复。

**对 P4454 的修正。** 首轮发现组第二句式只 43/96 直接答唯一颜色，停止并改为填空，复用第一句式 96 题已有前缀。修订版发现 24 名、验证 80 名，各 8 题。按物名切分，非严格按属或原料切分。验证 640 题有 574 道本来以唯一颜色开头。关 9998 后白色失 127/204（99 转别色、27 非色、1 并列），其他色失 13/370。外部白色失 29/34，内部失 98/170。扇贝原来内外均白，关闭后四个问法都是外棕内白，内部白色优势仍下降。不能把首词保住视为无损。只验证读出行为，没有独立事实标签。

**判决和限制。** [主试](tests/gpt5/result/p4455/panel2/local/conclusion.json)中 7339、15287 幅度仅为目标 0.612、0.413，严格选择性未过。另按发现组匹配唯一合幅单元 15391，单关仅失白色 3/204，再加四个逐题同幅方向，[补试](tests/gpt5/result/p4455/panel2/matched/local/conclusion.json)内外两项通过，原判不覆盖。发现组用 9998 乘积预测验证组关闭造成的白色优势变化，RMSE 1.114，恒定偏移 3.392，句式次序部位均值 2.911。新两套句式中 B33 MLP 对中心化外减内差的协方差份额 44.11%、49.29%，进入 B33 前已有 53.76%、44.91%。发现选中第 3503 号，实际关掉后目标上投影差的份额仅 2.44%、2.66%，低于 10% 门，输出变化也低于门槛。停止将其当作单一主路径。

**P4455 复查入口。** `python -B -X utf8 tests/gpt5/p4455_verify.py` 可本地 CPU 核验。已有 [B33 前全位置、逐层四位置与 B33/B34 原生乘积清单](tests/gpt5/result/p4455/panel2/local/index.json)和[补试清单](tests/gpt5/result/p4455/panel2/matched/local/index.json)。后续组干预和新材料见第 18 节。

## 18. P4456 · 9998 的跨材料白色效应、上游组失效与统一调分反例

**2026-12-18 19:00，本机 Qwen3-14B。** [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L2192) · [两组原场清单与查重回执](tests/gpt5/result/p4456/verification.json) · [各臂分母及损失](tests/gpt5/result/p4456/comparison.csv) · [补充查重](tests/gpt5/result/p4456/birds/offset/preflight.json) · [补充复算清单](tests/gpt5/result/p4456/birds/offset/local/index.json)。三次只读查重均无相同分析键，按用户要求跳过中心归档，未登记上传。9 项工程检查通过。只在原模型末位干预和复算，未改权重，未跨节点验证。

**先看反例。** [鸟类逐题表](tests/gpt5/result/p4456/birds/local/cases.csv)的美洲鹮鹳 b9，参考躯干白、飞羽黑。原来两处都答白，关 9998 后回答灰、黑。四个问法的总分仍是 4/8，答对的部位完全对调。关 B33 正向组后本例 8/8，统一压白也能在 11 色内达到 8/8，单例成功不足以证明事实定位。[逐种来源](tests/gpt5/p4456_references.tsv) · [鸟类结果](tests/gpt5/result/p4456/birds/local/conclusion.json)。

**新题判决。** 8 种校准、32 种留出，冻结的食物候选未按鸟类结果重选。留出 256 题原答对 135，关 9998 丢 53、纠正 9，余 91。白色丢 52/65，其他丢 1/70（其中原正确黑色占 53/70）。按物种等权的损失率差为 82.61 个百分点，物种重抽区间 67.87–94.52。15391 幅度比 0.892，白色丢 0/65。原先错答白的 9 题中有 7 题纠正。[同种两处原本都对的 36 对](tests/gpt5/result/p4456/jointly_correct.csv)来自 13 种，关后白色丢 30、另一部位丢 1。[开封后统一调分复算](tests/gpt5/result/p4456/birds/offset/local/cases.csv)中，P4455 的乘积公式预测关闭造成的白色分差变化，RMSE 0.898，统一调分 2.702。各自模拟的 11 色胜者与关闭后相同 240、220 题。5 题的非白胜者变化无法仅靠调白复现。这里检验的是首词和分数，不是定位某一物种事实。

**上游和同色限制。** [原题组干预](tests/gpt5/result/p4456/local/conclusion.json)复用 P4455 的 B33 输入，24 个发现名选组，80 个旧验证名已开封。关正向 128 项使 9998 上投影沿中心化部位差方向减少 56.68% / 59.81%，负向组反号，联合仅 28.09% / 34.12%。普通幅度配对 84.38%、82.81% 均未到 90%，严格判决未通过。鸟类按非白减白、不中心化，正向组仅 5.09% / 6.57%，未到 15%。两套定义不能作领域降幅相减。两批只恢复上投影或只移入上投影的残差均大于 50%。[80 对同部位、同答白、相近分差的旧题](tests/gpt5/result/p4456/local/pairs.csv)中，关组的上投影减少量之差预测 RMSE 0.173，零差 1.892。直接关 9998 的输出变化之差预测 2.186，反而差于零差 1.927。停止把 9998 当成单物体地址，停止在旧题扩大组规模。

**P4456 复查入口。** 本地 CPU 先用 `python -B -X utf8 tests/gpt5/p4456_verify.py` 和 `python -B -X utf8 tests/gpt5/p4456_offset.py verify`。保留 [B33 原生列排名](tests/gpt5/result/p4456/local/ranking.csv)、[食物干预清单](tests/gpt5/result/p4456/local/index.json)和[鸟类四位置全层、B31–34 全单元、进入 B33 前全部位置](tests/gpt5/result/p4456/birds/local/index.json)。全部旧题与本次 40 种均已开封，后续只作发现。鸟类白与非白部位自然上投影差的固定尺度分解至 B30 已有 38.11%，B31、B32、B33 的 MLP 增量分别 14.37%、18.33%、19.10%。完整乘积恢复及新问法结果见第 19 节。

## 19. P4457 · 9998 完整乘积、同色读出和新题反例

**2026-12-18 19:23，Qwen3-14B 本机完成。** [GPT5 正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L2272) · [六次查重、方案与产物哈希](tests/gpt5/result/p4457/verification.json) · [路径误差](tests/gpt5/result/p4457/paths.csv) · [局部选择复核](tests/gpt5/result/p4457/selection.csv)。按用户要求跳过中心归档，无登记上传、无独立节点复现。13 项检查通过，四项完成，两次停止。没有写权重，标量读出双向通过仅指特定保护范围，不能宣称编辑成功。

**完整乘积仍不够。** 在旧 640 道食物题及 256 道鸟类题上复用 B33 前缀，固定原 128 项，交换 B34 注意力后残差、其他乘积、9998 上投影及门。12 个条件中四个旧条件逐项复现。[两组三因子实验](tests/gpt5/result/p4457/local/conclusion.json)中，恢复完整 9998 乘积后白色分差变化的 RMS 仍剩 64.6% / 73.4%，只交换乘积也留 63.0% / 76.7% 的复现误差。两批两问法均未到 50% 要求。此前缺口不能只由门解释。R、其他单元、完整乘积的有符号投影份额在食物约为 18%、10%、71%，鸟类 37%、5%、58%，只按本次干预定义。保留 [B34 全单元及干预清单](tests/gpt5/result/p4457/local/index.json)。

**同色物体读出失败。** [旧题](tests/gpt5/result/p4457/address/local/conclusion.json)按部位和物名去重，有 57 对在四种问法均答白，仅含 36 个物名。两套独立拟合、每个方向最强保护响应不超过最弱目标 10%。B33 线性读出 28/57，平方后 57/57，单单元和 9998 单独均为零。平方会改变门槛的实际含义。[新问法](tests/gpt5/result/p4457/transfer2/local/conclusion.json)加入后六种方案均 0/57，在仍白的 16 对也为 0/16。新 640 题关 9998 丢白色 115/187，其他 12/360，按乘积预测同色对分差变化之差 RMSE 1.944，差于零预测 1.378。奶酪球内部始终答白，旧甲拟合的平方读出在新乙短尾句时误选外部，保护比从 0.39% 升至 74.56%。

**定位失败边界。** [同题尾句检查](tests/gpt5/result/p4457/ending/local/conclusion.json)显示新乙换回旧长尾句时稳定白色对由 16 增至 30，双向仍 0/57。新甲长尾句单独加到旧题时有 43/57 对，加入拟合外保护后只余 18/57。两题干不能只按尾句解释。[前缀核验](tests/gpt5/result/p4457/prefix_check.csv)显示新乙两种尾句长度差一个词元，嵌入一致，hs[33] 前三个位置相对数值差约 1.1%。[首次索引错误](tests/gpt5/result/p4457/transfer/local/index.json)在加载模型前已停止，后用 transfer2 修正。[新甲短尾句试跑](tests/gpt5/result/p4457/swap/local/index.json)只有 43/96，未打开该格正式题，不继续该组。新乙只补采通过的 320 题。

**恢复入口。** `python -B -X utf8 tests/gpt5/p4457_verify.py` 后接 `python -B -X utf8 tests/gpt5/p4457_prefix_check.py`，均本地 CPU。复用 [transfer2 四位置与 B31–34 原生场](tests/gpt5/result/p4457/transfer2/local/index.json)、[新乙同题对照](tests/gpt5/result/p4457/ending/local/index.json)及[逐目标保护](tests/gpt5/result/p4457/ending/local/audit.csv)。误选分解与路径检验已在第 20 节完成。

## 20. P4458 · 物名、内外部位与 B34 第 9998 号的因果作用

**2026-12-18 19:45，Qwen3-14B 本机。** [GPT5 正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L2340) · [四次查重、脚本及产物哈希](tests/gpt5/result/p4458/route/verification.json) · [控制偏差](tests/gpt5/result/p4458/verification.json)。按用户要求跳过中心归档，无登记上传。11 项检查、CPU 复算与两次 GPU 端点重放通过。全部材料已开封，未独立复现、未编辑权重。

**物名第一仍会误选。** 复用 2,336 题，旧两式分别拟合，80 个目标物名均已见。新甲长、新乙长、新乙短记 A、B、S。[四位置全层](tests/gpt5/result/p4458/local/cases.csv)在答案前测得 A、B 两长问法的部位、联合读出分别从 hs[23]、hs[27] 连续三层满足分离条件，只定位读出。B33 乘积的物名识别均 100%，B 的联合识别先物名 98.75%，先部位 65.63%。[旧平方读出](tests/gpt5/result/p4458/local/breakdown.csv)在 B 的 160 目标 × 2 拟合中，仅同物另一部位就有 317 次越过最弱目标 10%。奶酪球内部十问都白，旧甲拟合的外/内响应比 A 5.41%、B 51.94%、S 74.56%。[A 从 43 对降到 18 对](tests/gpt5/result/p4458/local/pair_losses.csv)全部由另 24 个食物名的题触发，鸟类 0 对。

**外加部位判据未通过。** [16 个单元分开判内外](tests/gpt5/result/p4458/comparison.csv)，扩大保护后 A、B、S 分别 26、1、0 对通过，B 中仍同答白的 30 对为零。给真实部位并仅保护食物也只到 29、17、4 对。57 对只有 36 个物名。该诊断不能部署或视为普适上界。

**实测路径。** [B33 同物内外互换](tests/gpt5/result/p4458/intervention.csv)仅换末位置乘积。16 项在四个长问法均未达到原颜色分差缩小 10% 的门槛，等幅对照 148/3,200 超差，停止特异性判断。全量互换缩小 49.35%–54.65%，实际双向对调仅 2/245 组。另用[原生完整乘积干预](tests/gpt5/result/p4458/route/summary.csv)，不用上述失配对照。新甲先部位的虾肉题 `n91:0:PN:1` 原答白，全量换后粉，单独恢复 9998 回白，只移入 9998 又变粉。先物名时五种操作均粉。四个长问法恢复 9998 后仍留下 73.08%–97.57% 的分差变化，移入误差 75.08%–97.71%，均未过 50% 门。含白题组的投影通常更大，新乙长仅 9 个含白物名，跨格构成不同。限于共享白色效应与局部因果，不据此推断单物事实存储。

**复核和恢复。** 依次运行 `python -B -X utf8 tests/gpt5/p4458_verify.py` 和 `python -B -X utf8 tests/gpt5/p4458_route_verify.py`，均为本地 CPU。复用[交换态 B34 全单元和路径结果](tests/gpt5/result/p4458/route/local/index.json)、[两端原始色词和后六层](tests/gpt5/result/p4458/exchange/local/index.json)及[逐对分差](tests/gpt5/result/p4458/route/local/pairs.csv)。跨问法对齐及其余路径见第 21 节。

## 21. P4459 · B34 共同九项传递内外色差，单物体选择未解

**2026-12-18 20:04，Qwen3-14B 本机。** [GPT5 正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L2440) · [五次查重及产物摘要](tests/gpt5/result/p4459/scale/verification.json) · [三路与等数量比较](tests/gpt5/result/p4459/paths.csv)。用户要求跳过中心归档，未登记上传。10 项检查和两次 CPU 复核通过。旧题已暴露，未见新物义家族确认，未写权重。

**不能单归因于问法。** [匹配表](tests/gpt5/result/p4459/local/pairs.csv)中 A 与 B 固定物名、顺序、有序原答色对仅 13 组 9 名。再把原色差及 B34 残差变化长度限制在 1.5 倍内，没有共同组。四种长问法旧甲、旧乙、A、B 的异色组为 76、76、66、27。P4458 上游互换经 B34 三路交叉的有符号投影，注意力后残差占 22%–41%，其余乘积 47%–55%，9998 占 4%–31%。[实测关闭](tests/gpt5/result/p4459/hue/local/pairs.csv)中 15391 影响棕色 69/120、其他色 10/454。9998 影响白色 127/204、其他色 13/370。共享色偏好不能当作物体专属地址。

**共同九项原生干预。** B34 末位置下投影前乘积 4422、7339、9171、11355、13385、13449、15287、15391、9998，来自色词条件与幅度两套 17 项的交集。两项 15391+9998 四格均未同时通过 50% 恢复与移入门。九项恢复残差 30.7%–44.3%，单独移入误差 34.5%–46.3%，四格均过，S 仅 7 组且未过。两种 17 项均过因果门，色词排序没有达到相对幅度两向均好 10% 的要求。新甲先部位花生内部 `n56:0:PN:1` 单换 9998、15391 均白，合换两项或九项答棕，全换后恢复九项回白。旧乙同序全换答黄，九项却答白。未证明最小性、唯一性或跨家族推广。

**预测和保护边界。** 色词 17 项冻结预测在 B 相对误差 62.98%，主试失败。[补试九项](tests/gpt5/result/p4459/scales.csv)用原题末状态逆 RMS 调整权重读出，四格 ΔD 误差较按模板校准低 18%–28%，B 的配对区间跨零。需要已知两态 B34 乘积、原题 logits 及未干预末状态。57 对旧同色物体的差异可用于预测复核。原表 guarded 共用一种处理，双向保护条件在代数上冲突，不能作为编辑成功率。

**数值勘误。** P4459 对照表旧甲两项的移入误差为 55.145968%，直接保留一位小数为 55.1%。正文的 55.2% 来自二次舍入，判据使用原数，结论不变。

**恢复和下一步。** CPU 依次执行 `python -B -X utf8 tests/gpt5/p4459_verify.py` 和 `python -B -X utf8 tests/gpt5/p4459_scale_verify.py`。复用[权重和预报](tests/gpt5/result/p4459/local/index.json)、[各路径实际输出](tests/gpt5/result/p4459/cube/local/index.json)、[九项及等数量对照](tests/gpt5/result/p4459/compare/local/index.json)和第 20 节的 B34 两态原场。停止旧题重排组、调尺度补主判据。上游预报、单元交叉和双向保护筛查见第 22 节。

## 22. P4460 · 第 9998 号单元的上投影与物体保护

**2026-12-18 20:24，Qwen3-14B 本地完成。** [GPT5 正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L2542) · [四次只读查重及产物身份](tests/gpt5/result/p4460/verification.json) · [主结果](tests/gpt5/result/p4460/summary.csv) · [首词 ID 核验](tests/gpt5/result/p4460/token_ids.csv)。按用户要求跳过中心登记上传。两个 GPU 作业串行，四项同机复算与九项检查通过。80 名五式 1,600 题均已开封，另有拟合外保护。全词表首词与颜色分差分开。无新物名盲测、独立节点、持久权重写入或重载验收。

**单元自身与整组要分开。** [花生内部](tests/gpt5/result/p4460/single/local/cases.csv)新甲长先部位 `n56:0:PN:1`，白相对其他色分差原 +2.500，单换 9998 仍白 +1.125，单换另八项仍白 +0.375，九项同换答棕 −1.250。四长式两端均有唯一首词的 1,251 题中，单换 9998 改变 61 题的首词 ID，只换上投影重现 57 题，只换门 3 题。以上分母限 9998 已改变首词的题。以九项改变首词的 156 题为分母，单换 9998 仅重现 53 题。

**单元主检验保留失败。** [三因素交叉](tests/gpt5/result/p4460/single/local/conclusion.json)先保持另八项原样，再保持八项已移入。9998 上投影复现和恢复自身异色 D 的八格点估计均过，白色分差 M 仅 7/8。B 原背景效应 RMS 0.245765 未达 0.25。9998 单独代替共同九项的 D 误差依次 64.2%、60.7%、61.9%、96.9%，恢复残差也都超过 50%。B 只有 16 个物名，区间宽。不能将单元内部投影份额直接解作最终因果份额或事实存址。

**可复用的上游计算。** 从自然 B33 内外乘积差、B33 下投影和原题 B34 注意力后残差预报，重算 RMS、九个上投影与 SiLU 门，无需输入处理后乘积。[四个长问法](tests/gpt5/result/p4460/local/conclusion.json)九乘积误差 3.36%–3.75%，ΔD 17.20%–19.84%，同白 57 对的分差变化之差误差 45.24%–67.94%，最坏单题白分差误差 3.553。仍需另一部位自然激活、原题末态尺度和 logits。[九项干预](tests/gpt5/result/p4460/path/local/conclusion.json)只换上投影的复现误差 18.8%–29.8%，只换门 78.7%–89.3%。B33 导数前 32 项只有旧乙双向过门，旧乙同白配对预测反比零差稍差，未找到充分来源。

**改写候选停在局部。** [41 套独立目标更新](tests/gpt5/result/p4460/addresses/local/summary.csv)用同一基线求改甲保乙和改乙保甲，统一棕色。第 9998 号单行在拟合题通过 57/57，加拟合外 192 道食物和 256 道鸟类，四种候选全为 0/57。长式联合仍同白的 30 对也为 0/30。[花生内部](tests/gpt5/result/p4460/addresses/local/cases.csv)单行更新的局部最低目标变化 1.461，外部 0.936，超过十分之一限制。这是固定输入下的局部棕白平均分与写入向量保护筛查，未测改写后模型输出。

**恢复与停做。** 依次执行 `python -B -X utf8 tests/gpt5/p4460_verify.py` 和 `python -B -X utf8 tests/gpt5/p4460_token_verify.py`，勿重跑 local。复用[全部 B33 排序](tests/gpt5/result/p4460/local/ranking.csv)、[原生参数与冻结预测清单](tests/gpt5/result/p4460/local/index.json)、[九项输出](tests/gpt5/result/p4460/path/local/index.json)、[单元交叉](tests/gpt5/result/p4460/single/local/index.json)和[局部更新](tests/gpt5/result/p4460/addresses/local/index.json)。停止旧题扩组、放低阈值和单行拟合补过门。末位置定位、单题预测及最坏干扰复核见第 23 节。

## 23. P4461 · 末位置先传部位效应，随后传物名效应

**2026-12-18 20:46，Qwen3-14B 本地。** [GPT5 正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L2644) · [六次查重、状态及哈希](tests/gpt5/result/p4461/verification.json) · [五边界汇总](tests/gpt5/result/p4461/boundary_summary.csv)。用户指定跳过中心归档。只读查重，无登记上传。首段 GPU 计时变量被行偏移覆盖导致误停，原始失败保留，已由 resume 接续，三个重叠结果逐值相同。十项检查与同机 CPU 复算通过，未改模型权重。沿用已开封食物题和保护题，无新家族盲测。两目标仍未闭合。

**先看花生。** [新甲长先部位](tests/gpt5/result/p4461/resume/local/cases.csv) `n56:0:PN:1` 原答白，白色领先 +2.500。仅换答前末位置，前文保持原题。hs[27] 换入花生外部已答棕 −8.375，换入腰果内部白色领先 +3.250，尚未接近腰果自然 +5.500。hs[33] 分别为 −10.375 和 +5.875。四长式两端首词唯一且不同才计数。hs[27] 换部位后 510/632 跟随来源首词，换物名 86/760。hs[33] 分别 612/632 和 731/760。首词含非色词，有方向且重复，不能当作独立改色率。

**排除两种处理分母不同。** [相同 38 对物名](tests/gpt5/result/p4461/matched/local/comparison.csv)每对两名各自内外四题。两种互换都应反转同一自然交互。hs[27] 白色分差交互复现误差按部位、物名分别为 14.53%、83.52%，9998 本身为 14.75%、72.26%。两种词序同向。hs[33] 白色分差误差降到 5.24%、7.69%。hs[27] 两者都充分的主假设失败，hs[33] 单列检验通过。只能限定传递区间。另加同一个来源首词与分差匹配仅余 9 对，不能排除词汇难度差异。

**原生注意力头。** 36 名旧题排序，另 40 名 640 行验证，[B23–32 每层 40 头](tests/gpt5/result/p4461/heads/local/ranking.csv)在输出投影前移入来源末位。按部位变化第一 B31/H15，按物名第一 B32/H11。部位首词跟随数第一名 3、前八 116、余下 392 个 109、全组 280，分母 330。物名分别 18、133、206、407，分母 430。[全部头](tests/gpt5/result/p4461/head_summary.csv)两种因素对自然白色分差的误差均低于 15%，两组前八在相应四长式 × 两个读数的复现及剩余作用联合检验各 0/8。未匹配剂量，未证明最小性。结果文件中的 `None` 表示物名单头。

**局部可预测，精确保护仍失败。** [每次只看本题](tests/gpt5/result/p4461/natural/local/performance.csv)，24 个另选物名校准。hs[33] 末位九项读出只通过 1/8。hs[34] 即 B33 完成后，9998 预测误差为均值基线的 1.9%–2.7%，同白 57 对的白色分差误差却为零差的 88.9%–259.9%。[原 41 个 9998 单行方向](tests/gpt5/result/p4461/split/local/groups.csv)最坏误伤物名，进入 B33 前命中 24，注意力后 24，加该题 MLP 写入后 40。只去掉注意力直接加项保留 39，MLP 仍以注意力结果为条件。能预报误伤不等于防止误伤。

**恢复入口。** 只用 `python -B -X utf8 -u tests/gpt5/p4461_verify.py` 做 CPU 复核。勿重启失败入口或重复已跑的 local。保留[前段自然头与干预末位](tests/gpt5/result/p4461/local/index.json)、[续跑](tests/gpt5/result/p4461/resume/local/index.json)、[单题预测](tests/gpt5/result/p4461/natural/local/index.json)、[头组干预](tests/gpt5/result/p4461/heads/local/index.json)。停止旧题扩头和单行补门。同白分差的分解和自然互换见下一节。

## 24. P4462 · 第 9998 号单元能改变白色优势，单独交换会误伤同白物体

**2026-12-18 21:09，Qwen3-14B 本地。** [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L2770) · [前四次查重及复核](tests/gpt5/result/p4462/verification.json) · [后续阻断查重和复核](tests/gpt5/result/p4462/follow/verification.json)。按用户指令跳过中心归档，只读查重，无登记上传。复用开封食物题，无新盲测、权重改写或重载。存储规模和单条持久编辑仍未解决。

**同白反例。** [旧式先问物名再问内部](tests/gpt5/result/p4462/follow/examples.csv)，花生仁和碧根果仁原先首选白，领先最强竞争色黄 0.250 和 3.125。只在末位对调 B34 第 9998 号乘积，反而变成 −1.250 和 4.375，花生仁首选黄。交换整个 B34 后末位则是 3.500 和 0.125。原 A 式花生仁和腰果仁是另列的演示对。勿把暂时调分当作物体地址或永久写入。

**先查筛选。** P4456 在旧题条件格按白色优势差不超过 0.5 选过候选对。P4457 的 57 对在其他问法不保证接近。[只读 hs34 的单题预测](tests/gpt5/result/p4462/competition/local/prediction.csv)比较原 57 对、原 41 端点的另 583 对、旧四问均白的 44 端点全部 718 对等。old0 原九项误差对零差基准从 2.599 降到 1.247，筛选放大失败。联合九项和提前色词读数未过四式标准。可复用[十一色读数、胜者和分层账本](tests/gpt5/result/p4462/competition/local/data.npz)及[竞争色分解](tests/gpt5/result/p4462/competition/local/decomposition.csv)，回看最终胜者与最终尺度不得充当早期预测。

**同白双向交换。** 原 57 对和同端点池另抽 57 对，四式两顺序双向，另加演示对，1840 行共 328 条不同原题。[分组检验](tests/gpt5/result/p4462/readout/local/groups.csv)中原组与随机组 × 四长式 × 全部或仍同白共 16 格，有重复。9998 调分幅度 16/16，单项、九项、全 MLP 的来源分差和 11 色双误差各 0/16。整末位双误差 15/16，联合保护 13/16，固定 A 保留组连正对照分差也未过。两边两顺序仍同白的 [1452 行](tests/gpt5/result/p4462/follow/retained.csv)只有 294 条不同原题。单换 9998 失白 22 次涉及 17 条原题，其中 5 次仍领先所有候选色。须检查全词表唯一首选。

**后五层的响应。** 保留 9998 交换，固定接收方 B35–39 两类写入，白色优势变化 RMS 2.809、失白 50 次。自由重算为 1.685、22 次，恢复 30 又新损 2。依据该批现象后选 B36，[只固定 B36 MLP 输出](tests/gpt5/result/p4462/follow/local/groups.csv)损失升至 47，单独固定该层注意力输出为 21。整段只固定 MLP 为 74，只固定注意力为 9。整段及 B36 的投影判据分别仅过 5/8、6/8。校正有条件，控制需要未受干预时的逐题原值，未得到可部署的编辑器。

**复算和停做。** 运行 `.venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4462_audit.py`，同机 CPU 复核已通过。保留初版命名冲突的失败、[hs40 检查点](tests/gpt5/result/p4462/path/local/index.json)和[读出修复](tests/gpt5/result/p4462/readout/local/readout_checks.json)。末批先做完 64 行归约再裁尾，原分数完全复现。切勿重跑已完成的 local、重筛 57 对或把注意力整段固定当作保护方案。

**P4462 留下的问题。** 冻结新物名、同义问法、部位和状态，以未按分差筛过的同白组和小分差近邻分开验收。比较先预报每种颜色再竞争、直接预报白色分差、统一调分，事先点名最坏保护对象。对同一前缀分开移入 B34 注意力后残差与 MLP 写入，测组合救援和等剂量单元对照，复核 B36、B39 是否能跨家族预报失白。只有保护筛查通过才做同新色的改 A 保 B、改 B 保 A 两套独立副本及重载。

## 25. P4463 · 物名嵌入、条件寻址与单条颜色改写方案

**2026-12-18 21:43，方案讨论。** [完整方案与推进门](research/gpt5/docs/AGI_GPT5_MEMO.md#L2880)。未启动新实验，未查中心或归档，无新结果。参数、题量与阈值均为待冻结建议。执行时先按第 6.2 节只读查重和核对总预算。只做颜色，无多步推理。

**先做材料。** 拟选 128 个全新物义作开发，能核实的造两种名称、两部位、两语序、两句式，全部齐备共 2048 个自然提示。颜色由外部依据确定，模型稳定偏好另列。扩大普查的目标才是 2048 个不同物义，按家族分开发、确认、锁箱。不能把旧材料、别名、照片或同一物体不同部位当作新物义。原花生仁与碧根果仁只作开发示例。

**输入端的关键对照。** 当前 Qwen3-14B 的输入表和输出表不共享。若只改输入行，别名的完整题面未用到任何被改词元，确定性首步输出必不变。先核实别名词义和分词，再与共享权重修改比较。原始整段换名只校准接线。探针按类别内例外、同物不同部位、未见家族与词形基线比较。避免重复[旧 1061 物名嵌入预测](research/glm5/docs/AGI_GLM5_MEMO.md#L20940)、[逐层钉回嵌入](research/glm5/docs/AGI_GLM5_MEMO.md#L23555)和[B0 后色方向注入](research/glm5/docs/AGI_GLM5_MEMO.md#L23721)。

**后续条件。** 复用 [P4457 定位筛查](tests/gpt5/p4457_transfer2.py)、[P4460 单行筛查](tests/gpt5/p4460_address.py)和 [P4462 干预](tests/gpt5/result/p4462/follow/verification.json)。补固定接收者前缀的 B34 残差与 MLP 写入交叉，检验 9998、B36 和 B39 的跨家族作用。先盲报最坏误伤，与统一调分、输入行、单层和多层低秩比较。保护筛查达标后，才做同新色双向独立合并重载。全词表唯一首选、完整生成及保护集联合验收。P4457 的 0/160 与 1272 条保护属于外部定位筛查。未用引文中的 53.36% 标记破解进度。

## 26. P4464 · 物名嵌入与 B34 的同事实别名交换

**2026-12-18 22:20，开发证据。** [完整记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L2956)和[五份只读查重回执、哈希及复算结果](tests/gpt5/result/p4464/verification.json)。CUDA Qwen3-14B，用户要求跳过归档，未登记、未上传、未改磁盘权重。AGENTS 第 17、18 条继续适用。复核运行 `.\.venv\Scripts\python.exe -B -X utf8 -u tests/gpt5/p4464_audit.py`。同机复核首版命名问题已修，勿重跑 local。

**材料与停止门。** [USDA 同源资料](tests/gpt5/result/p4464/source/README.md)核对俗名与学名。128 种、49 科、2048 道无给色题，16 种预试与 112 种主批均属开发。果实或种子是合并字段，不能冒充果肉。主批严格 740/1792，[八问全对](tests/gpt5/result/p4464/natural/local/pairs.csv)花 30 种、果实或种子 17 种、两者仅 7 种，未达 20 种。不能据此启动双部位编辑验收、估计百万容量或当新盲测。

**输入单改的边界。** [按科五折](tests/gpt5/result/p4464/decode/local/metrics.csv)加静态嵌入的组合比最强部位先验对数损失高 8.69%。hs34 能更好预测模型分数，外部标签仍未优于部位先验。[输入行白棕旋转](tests/gpt5/result/p4464/input/local/conclusion.json)只影响查到修改行的输入。未命中 1208 题含全部学名题，首步全词表与原值逐位一致。两语序净优势 0.039、0.035，均不过 0.25。主批 728 道命中题里正向丢 21、得 14。停止用独改俗名输入行覆盖不共享词元的别名。

**9998 的反例。** [逐题](tests/gpt5/result/p4464/cross/local/cases.csv)查 `alias_ILCO:common:0:PN:flower`。同一植物 large gallberry 和 Ilex coriacea 的花色本来都答白。学名的 9998 移入俗名题，白色优势 +0.375 变 −1.125，首选红。只换残差 +1.625，只换整 MLP −0.125，整个 B34 末位 +0.625。[单字段稳定组](tests/gpt5/result/p4464/cross/local/pairs.csv)共 47 条事实、40 种、21 科、376 道不同原题，别名及同色物种双向共 744 行。配对类型 × 语序四格，9998 调分 4/4，来源双误差 0/4，九项、整 MLP、残差各 0/4，整末位 4/4，整末位再要零首选损失仅 1/4。单换 9998 损失五次均在部位在前。锁定 B36 或 B39 单模块均未通过本批补偿门。干预只读首步。

**恢复入口。** 本地保留约 6.05 GiB，复用[问题与位置](tests/gpt5/result/p4464/natural/local/questions.json)、[五折预测](tests/gpt5/result/p4464/decode/local/predictions.npz)、[完整前缀 hs34](tests/gpt5/result/p4464/cross/local/hs34.npy)、[写入与门乘积](tests/gpt5/result/p4464/cross/local/native.npz)。先补参照清楚的双部位、双名称物义，单列状态与多解。基于原场预测不同语序下的各色竞争和最坏误伤，分家族冻结验证。不要重跑本批相同旋转或交换。通过材料和保护筛查再做两套同目标色副本、重载与改写验收，仍不做多步推理。

## 27. P4465 · 全位置权重变化与可提前预测的误伤

**2026-12-18 23:14，仍为开发证据。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3026)、[主复核](tests/gpt5/result/p4465/verification.json)、[补充检查](tests/gpt5/result/p4465/checks.json)。六项只读回执见记录，按用户要求跳过归档。CUDA 串行 Qwen3-14B，未改磁盘模型。AGENTS 第 17、18 条保持。复核 `.venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4465_audit.py` 和 `tests/gpt5/p4465_close.py`，勿重复 local。

**先报再测。** 在 P4464 原 2048 题上按清洁输入逐层传播导数，先保存[名单](tests/gpt5/result/p4465/predict/local/risk.json)，再在内存将 B34 下投影第 9998 列分别乘 .75、1.25、.5、1.5，所有位置统一生效。ILCO 部位在前问法一的俗名题 .75 倍实测白转红，白色优势从 +.375 到 −.500，学名白红并列，均与预报一致。[主批](tests/gpt5/result/p4465/trial/local/pairs.csv)两小剂量的十一色变化相对误差 .347 和 .363，第二项未过 .35。提前列出的 74/740 道保护题抓到全部 30 和 22 次原唯一首选损失，直接投影也做到。10/93 物种名单均抓到 10/16，预算上限不足 80%，总门失败。全前缀比分别只传播末位的增益不足 1%，但大剂量末位干预各漏 3 次实际损失。

**保护与数值。** [事后预算](tests/gpt5/result/p4465/coverage/local/pairs.csv)两方向要覆盖全部受损物种分别需核查 45 和 42 种。去掉外部标签筛查后 1703 道原有唯一颜色首选的题，各有 87 和 76 次首选或唯一性改变。47 条稳定事实 × 四档缩放无一在双名称八问中一致改成同一新色。30/22 次损失包括 9/11 次并列。旧 CPU 近似重放失败保留；[原生输出头](tests/gpt5/result/p4465/native/local/pairs.csv)逐项重现。RONE 的 brown 与词元 p 并列不可解释为改成紫。干预只看首步。连续末层误差诊断不能补过原门。

**材料与下一步。** [183 项来源审查](tests/gpt5/result/p4465/sources/local/cases.csv)严格双名称单值异色仅 2 项且已用。MEAR4 可能白或粉，CEAM 存在花色来源冲突。优先独立核实部位、状态和允许色集合。复用 P4464 的 376 条与[补齐 1672 条前缀](tests/gpt5/result/p4465/predict/local/missing34.npy)、[逐层敏感度](tests/gpt5/result/p4465/predict/local/sensitivity.npz)、[实测末位](tests/gpt5/result/p4465/trial/local/states.npz)。下一步先判多别名目标和逐项保护约束能否同时满足，再测条件化多列候选。单列全局缩放停做。双部位、双向同新色重载均未解决。

## 28. P4466 · 九列干扰下界、跨名称联合写入与近邻反例

**2026-12-18 23:40，开发材料，两个总目标均未解决。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3099)、[六项复核](tests/gpt5/result/p4466/verification.json)、[第七项近邻复核](tests/gpt5/result/p4466/neighbors/local/index.json)。七项均只读查重，按用户要求跳过归档。AGENTS 第 17、18 条不变。复核用 .venv/Scripts/python.exe -B -X utf8 -u 依次执行 tests/gpt5/p4466_audit.py 和 tests/gpt5/p4466_neighbors.py verify。勿重复 local。Qwen3-14B 本地串行，未改磁盘模型。沿用 128 种植物的 2048 题，[补齐非末位门乘积](tests/gpt5/result/p4466/keys/local/prefix.u16)与[原位置映射](tests/gpt5/result/p4466/keys/local/prefix_map.npy)可复用。每行 BF16 原始位，23638 × 17408，映射负值排除末位与补齐位。末位另沿用 P4464。

**停止单列和原九列寻址调参。** [精确证书](tests/gpt5/result/p4466/witness/local/witness.json)用 384 个其他科保护末位重构各目标的一道题。在指定九列上任意秩的 B34 下投影变化，46 个方向各自至少一道保护题的线性改变量下界为目标的 37.3% 或以上，中位 74.7%，单列 9998 最低 139%。ILCO 九列下界 97.6%。结论限原输入和输出乘法舍入前，不能推出实际改错答案或全模型无解。

**见过全部题与更换问法差别很大。** [首轮](tests/gpt5/result/p4466/address/local/pairs.csv)即使精确插值全部末位，前文仍全部超限。[增加 3963 个前文等式](tests/gpt5/result/p4466/capacity/local/history.json)后双向 8/23，[实际 BF16 合并局部矩阵](tests/gpt5/result/p4466/native/local/pairs.csv)降至 6/23。另用[固定末位逐方向压前文](tests/gpt5/result/p4466/project/local/pairs.csv)时，俗名、双名称、全物种仅第一问法、全部题暴露四臂，合并后八问目标达标 16、46、46、46 个方向。连续与合并均满足 10% 保护的双向配对分别 0、0、0、10 对。末两臂看过配对对象，仅限对照。共 40 种 21 科 23 对，相关且已开封。测的是 B34 局部写入，无终端改色或重载证据。

**下一步保护谁。** 双名称臂中 ILCO 花最弱写入 0.858，bitter cherry 峰值 0.046，另一部位 0.058，但同属白花 Ilex vomitoria 达 1.059。[事后统计](tests/gpt5/result/p4466/neighbors/local/conclusion.json)每方向在未拟合的 79 个其他物种中找同部位最大改变量，配对对象仅 1/46 次最坏。限定无共享目标词元的俗名，能比较同属与异属的 9 个方向均为同属中位值较大。样本相关，仅供分层。下一阶段优先核验双部位与状态、别名及允许色集合，按科隔离，交叉同属无共享词元和异属有共享词元。复用全场和 P4465 敏感度，检查更早的物名、部位联合选择能否跨名称保护近邻，并提前预测实际颜色分差。未达 P4463 独立配对和风险预报门前，暂停整模编辑，禁止将全暴露诊断改称验证。

## 29. P4467 · 末位换了物种，后续再次受前文影响

**2026-12-19 00:15，仍是开发证据。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3178)、[主复核](tests/gpt5/result/p4467/verification.json)、[补充复核](tests/gpt5/result/p4467/cube/local/index.json)。九项只读查重，依用户要求跳过归档，未登记上传，未改基座。复核用 .venv/Scripts/python.exe -B -X utf8 -u 依次执行 tests/gpt5/p4467_audit.py 与 tests/gpt5/p4467_cube.py verify。trace 原计分缺 csv 导入，保留失败索引，已由 summary 直接复用原矩阵完成计分，不重跑。AGENTS 范围不变。

**可复用材料。** P4464 的 65 项候补排除同义名重叠 ARNE，新增 64 种、1024 题，属与科都已出现。沿用 Qwen3-14B。[主组](tests/gpt5/result/p4467/natural/local/pairs.csv) 56 种中 7 种十六题全部对，未到 20。[逐项外部核查](tests/gpt5/result/p4467/botany/local/cases.csv)七种只有 Cornus mas、Prunus padus 在所查来源中获真花和成熟果实单色支持，不能验证合并的果实或种子字段。勿用白色苞片代替真花。保留自然四位置 hs0–40、[B34 原生乘积](tests/gpt5/result/p4467/natural/local/product.u16)及[映射](tests/gpt5/result/p4467/natural/local/index_map.npy)，12708 × 17408 个 BF16 原生位，包含末位，−1 为补齐。

**预测与干预。** [事前名单](tests/gpt5/result/p4467/forecast/local/pairs.csv)对新物种的[实测结果](tests/gpt5/result/p4467/risk/local/forecast_summary.csv)显示，hs33 岭回归前 7 识别最坏者 42/46，简单余弦 41/46，增益未过门。漏掉 720/1009 个超限组合，不能缩减保护集。同属可比较 23 个方向的最坏对象全部同属。ILCO 花对 ILCR2 的局部改动 .891，上限 .086。均非行为损失计数。跨名称、问法和语序的[联合匹配](tests/gpt5/result/p4467/summary/local/pairs.csv)在 hs27 换行仅 40/896，在 hs33 末位 629/896，联合预设主判未过。

**最重要的定位。** [B24 七臂](tests/gpt5/result/p4467/swap/local/pairs.csv)换末位注意力并重算 MLP，hs25 匹配供体 337/896，单换 MLP 106，原态 84。整末位交换后，[后续轨迹](tests/gpt5/result/p4467/cube/local/pairs.csv)匹配原物种与供体的计数从 hs25 的 84 与 411，到 hs26 的 343 与 165，再到 hs33 的 589 与 111。双方原答对且异色 108 个方向中整末位仅 3 次转供体首词，100 次保原色，阳性对照与样本门均未过。前文对 9998 自然差的四格投影系数 .903，非存储比例。等长双正确异色仅 2 个物种对，不能排除位置影响。

**下一步。** 补独立核验的等长同属异色与同色近邻，区分真花、苞片、成熟果实和种子。固定 hs25 末位，直接检验 B25–28 访问前文的词元和头，区分 QK、V/O、物名与部位，跟到 B34 的 9998 和首词分差。停止复跑本批末位交换和名单调参，保留完整保护集。未达 P4463 材料与保护门，不做整模编辑，不启动无关测试。

## 30. P4468 · 从物名嵌入追到前文读取和颜色答案

**2026-12-19 00:28，证据复核和下一阶段方案。** [研究记录与判据](research/gpt5/docs/AGI_GPT5_MEMO.md#L3276)。最近实测仍为 P4467。本轮未跑模型或新统计，未查重或归档。AGENTS 第 17、18 条保持。GLM P4417 只测显式给色后末层五候选翻转。Qwen P4464 未使用被改行的首步不变，不能回答颜色存在哪里。P4465 的五层近似仅适用于已测 B34 列扰动。P4466 的九列限制不外推到嵌入键。

**先检验前文如何影响末位。** 复用上节[四格原表](tests/gpt5/result/p4467/cube/local/cases.csv)和旧 192 种作开发，另核验独立等长等位、同属异色及同色保护对，统一部位和状态。固定 B24 后末位 hs25，B25 末位查询也相同。分别换键、换值、两者都换和自换，先核对整前文对 B25 输出的技术阳性，再分物名、部位、后缀与共享键值头组，重算后续块。原存四位置不能复原全前文，只补缺场。沿 B26–28 追至 B34 单元 9998 两支及其他单元，检验留出对象的颜色分差和完整词。新阈值仅为建议，实跑前冻结。

**停做条件。** 不把末位可识别等同于颜色采纳，不重复未触行测试或同一批整末位交换。等长阳性、独立配对和 P4463 保护门不足时，不宣称机制成立，不缩减保护集或启动整模编辑。跨别名、同色双向及重载验收保留。

## 31. P4469 · 等长前文回读、9998 直接作用与等强度对照

**2026-12-19 00:52，Qwen3-14B 开发证据。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3335)及[本机复核清单](tests/gpt5/result/p4469/verification.json)。六次只读查重，依用户要求跳过中心登记、结果上传与归档。AGENTS 第 17、18 条不变。仅花色，无权重编辑。按旧自然结果选对，未作新家族盲测。复用[配对](tests/gpt5/result/p4469/pairs/local/pairs.json)、[运行清单](tests/gpt5/result/p4469/path/local/index.json)、完整 hs25 前缀、B25 QKV 与头输出、52 臂 hs26–40 末位和 9998 两支。69 对异色、64 对同色各自内不重复，另 4 对同属异色。组间有重叠。以首词唯一且完整词同时正确的 438 和 394 个方向分别计分，补充组仅 10 个方向。没有核实全部参考标签。

**固定末位，换前文。** [配对区间](tests/gpt5/result/p4469/audit/local/conclusion.json)与[各条件统计](tests/gpt5/result/p4469/audit/local/pairs.csv)。B25–39 全程换前文 K/V，首步 404/438 转向另一物体。仅物名位置 384，其余位置一起换 1。仅 V 345，仅 K 22。B25 单块 9，B25–28 为 180，分差投影物名在先 0.517、部位在先 0.488，双顺序过半门未过。B29–33 为 132。B34–39 只换前文 2，不能据此否定晚层对已有状态的加工。

**B34 单元。** 全程交换后恢复 9998，首步 141 失、3 得，余 266，单独换入仅 61。分差投影增减约 0.222。[16 个等强度对照](tests/gpt5/result/p4469/strength/local/pairs.csv)单列仅 0–5 次转色，最大绝对投影 0.043。第 1 组共享 KV 单组 160，恢复 9998 后 88，先筛后测，未确认介导比例或唯一储存位置。

**完整词与反例。** [移动补齐失败](tests/gpt5/result/p4469/continuation/local/index.json)后改用[固定原提示位置](tests/gpt5/p4469_fixed.py)，842 个自然颜色词完全复现，39 个结尾符序列有别。[十条件 8420 行统计](tests/gpt5/result/p4469/fixed/local/pairs.csv)显示，全程恢复 9998 后完整词 265/438，非 266（greenish）；单独移入 61 次，双向均转仅 1/219。同色互换时只换物名失 24/394，单移 9998 失 12/394。还不是参数编辑。按口径区分首步、完整词和所有步均无并列。

**下一步。** 冻结第 1 组（查询头 5–9）作为待测候选，按科留出、整物种别名归组，补真花和成熟果皮资料核验。分 B25–28 与 B29–33 做单组交换和全换唯独保留该组，再到具体 W_V、W_O、9998 上投影的坐标。固定物名换部位，检验已对齐位置的局限。先读 [P4469 校验脚本](tests/gpt5/p4469_verify.py)与已存场。停止同批普扫、相邻列和等强度重跑。未过 P4463 材料和保护门，不做整模编辑，保留同色双向与重载验收。

## 32. P4470 · 从整段词嵌入到 B28/H6 再到 9998

**2026-12-19 01:32，Qwen3-14B，单模型。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3394)和[本机校验](tests/gpt5/result/p4470/verified_all.json)。八份只读查重回执，跳过中心登记、上传和归档。AGENTS 第 17、18 条不变。首次材料索引传参失败，换入口后完成。新科按旧 192 种定义。[两库或以上同意的材料](tests/gpt5/result/p4470/material2/local/pairs.json)不能保证观察来源独立。[严格自然基线](tests/gpt5/result/p4470/natural/local/conclusion.json)要求首选和闭合颜色词均正确。新科 290/692，96 对中只有 25 对至少一格双方可答，3 对两种名称可比。旧科新增物种 267/552，已有 NCSU 花果 227/336。干预仅计首步。主测自然全 41 层四位置及 hs25 前缀在 `natural/local`。

**哪些头读取什么。** 沿用 P4469，把旧异色对按科分成 25 对选择、27 对内部检验、17 对跨组。[层、头分开选](tests/gpt5/result/p4470/heads/local/conclusion.json)后再[测交点](tests/gpt5/result/p4470/focus/local/conclusion.json)。以 B25–39 全前文交换的供体色减原色分差变化为参照，β 为分差投影比，编号从零计。内部检验 B28/H6 为 0.156。[换新样本](tests/gpt5/result/p4470/transfer/local/pairs.csv)后新科全换 71/88，只换物名位置 68，其余 0。B28/G1 单层 13，省去 H6 余 2。仅 H6 为 7，β=0.126，同组优势 0.115 [0.089,0.169]，V 大于 K。旧科为 17/104、β=0.148。固定物名换花果全换为 114/144，B25–28 取 99，B29–33 取 3，H6 为 0、β=0.002。仅支持偏好，跨材料差异不等于同一物体上部位已分离。

**B34 的 9998。** [路径比较](tests/gpt5/result/p4470/transfer/local/conclusion.json)中 H6 换入后恢复 9998 的两支，新科 7 降至 5，投影损失 0.023 [0.007,0.046]，只移入两支为 2。旧科 17 降至 11。未证明唯一或普适中介。[原生坐标](tests/gpt5/result/p4470/rank/local/pairs.csv)前 32 维只恢复全换与 B28/G1 的上投影差 0.069、0.104。四种前 32 维干预均未恢复各自路径分差的一半。

**整段词嵌入如何进入这一头。** [逐层算法](tests/gpt5/p4470_bridge.py)和[29 层边界的实测](tests/gpt5/result/p4470/bridge/local/pairs.csv)。在 336 个方向存下 hs[0]–hs[28] 的全部相关词元及固定 B28 值投影，见 `bridge/local/span*.npy`、`scope.npy`、`Vhist.npy`。换入该层的物名 V 差与从供体扣除该差互为对照。分母改为仅换 B28/H6 物名 V 的分差变化，新科和旧科该分母相对全换仅 0.096/0.133。hs[0] 投影 0.128/0.104，均未过门。新科 hs[8] 起两语序持续达到标准，旧科 hs[10] 首次、hs[11] 失败、hs[12] 起持续。新科 hs[8] 分差投影 0.649，但 V 差误差仍为 1.196。事后扫描，只说明固定读取下的响应，不能认作存储层或容量。花果信号太弱，不给层号。

**下一步。** 在相同两物种上补独立资料的真花、成熟果皮、同属异色及同色邻居四格。先验证行为与别名覆盖，再在开发组拆 B5–12 注意力和 MLP 增量，检验 H6 所读物名与 B25–28 所读部位在联合干预、复原和未见科上的交互，预测 9998 和剩余分差，验完整词与同色损伤。先读[全链校验](tests/gpt5/p4470_verify_bridge.py)。停止重复同批逐层扫描和 32 维微调。未过 P4463 材料和保护门，不做整模编辑。保留同色双向、全保护集和重载要求。

## 33. P4471 · B5–12 两支的真实作用与同色保护

**2026-12-19 01:55，Qwen3-14B 已暴露样本。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3493)及[本机核验](tests/gpt5/result/p4471/verification.json)。六份只读查重，跳过中心登记、上传和归档，AGENTS 第 17、18 条不变。早期入口因父子索引路径错误未启动。请使用 [paths](tests/gpt5/p4471_paths.py) 的原场及 [audit](tests/gpt5/p4471_audit.py) 的计分。原场首次严格校验失败，[两条差异](tests/gpt5/result/p4471/audit/local/parity.json)只在未用的全词表归一项，各 1 个 FP32 刻度。全部 730 个原生末位及实际判分的 15 列一致。保留原判，不当独立复现。

**原位覆盖与完整生成。** B5–12 在变动的整段物名或部位替换另一侧的注意力输出 A 或 MLP 输出 M，重算后续全序列。[分差投影](tests/gpt5/result/p4471/audit/local/pairs.csv)改以两道自然题的供体色减本色分差变化为参照。[完整颜色词](tests/gpt5/result/p4471/words/local/pairs.csv)中，新科 M 为 64/88、A 为 14/88，旧科新增 M 为 85/104、A 为 13/104，同物花果 M 为 119/144、A 为 0/144。M 后只恢复末位 B28/H6 各余 57、75、118，只恢复末位 B34 第 9998 单元各余 54、65、64。单元对花果仍有作用。早层 M 使同色 46/394 个方向不能保持原色，恢复 H6 后 40，恢复 9998 后 29。保留 greenish-yellow 反例。数据是有向交换，包含身份变化，不能视为改写参数。

**同强度与单块。** [同位置对照、两者联合复原及单块统计](tests/gpt5/result/p4471/match/local/pairs.csv)仅测首步。自然物名差 M 范数约为 A 的 3.45 倍。同位置、同剂量加法，M−A 投影差新科 0.134 [0.041,0.238]，旧科 0.088 [0.037,0.138]。新科均只转 12/88。原位 M 后一起复原 H6 与 9998，首选仍转 47/88、65/104、65/144，同色仍损 28/394。按旧科选 B5 到新科投影 0.201，高于另七块均值 0.080 [−0.040,0.191]，未证领先。B9 偏部位、B11 偏物名只作探索。

**材料停做条件。** [895 条资料核查](tests/gpt5/result/p4471/panel/local/conclusion.json)与[四格候选](tests/gpt5/result/p4471/panel/local/edges.json)。同属两名称均等长且有异色部位至多 7 对，兼有同色部位至多 3 对。[R. sardous 的绿色果实明确为未成熟](https://plants.ces.ncsu.edu/plants/ranunculus-sardous/)，排除该对后混合条件最多 2 对，Rubus 仍有共享物种和多色问题。未达 20 对独立资料门，勿按单色成熟果皮启动确认。

**下一步。** 先读[全链校验](tests/gpt5/p4471_verify.py)、`paths/local/questions.json`、`scope.npy`、`5A.npy` 至 `12M.npy`、`last*.npy`、`heads.npy`、`units.npy` 和 `match/local/dose*.npy`。不重复整段扫描。围绕 B5、B9、B11 复算原生 MLP 门支、上投影与下投影，比较单元或小组和等强度对照。到新的留出科与别名上区分物名身份搬运与特定颜色例外，先预测同色邻居损伤再干预。保持 P4463 保护门、两副本同色双向及重载要求，暂不动整模权重。

## 34. P4472 · B5、B9、B11 的原生单元与 B34 第 9998 号

**2026-12-19 02:21，Qwen3-14B，本机已暴露样本。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3580)、[五阶段回执与完整哈希](tests/gpt5/result/p4472/verification.json)。只读查重，跳过中心登记、上传和归档。AGENTS 第 17、18 条未变。P4471 的早期失败和未用归一列差异照旧保留。只补三层原生门支、上投影、乘积，2,992 个对齐词元共 45,957,120 个 MLP 输出值逐位复原。

**物名与部位。** [局部贡献](tests/gpt5/result/p4472/rank/local/pairs.csv)按下投影的有符号贡献排序。B5 固定旧科物名单元 64 个，对新科写入差投影 4.9%，按两题每个词元的乘积差绝对值乘列长选 64 个则为 73.9%。留科花果固定 P64 投影 91.5%。[三层 16 臂首步](tests/gpt5/result/p4472/causal/local/pairs.csv)与[八臂完整生成](tests/gpt5/result/p4472/words/local/pairs.csv)。新科 25 对 88 方向，固定 N512 转向 11，逐词元 V512 转向 40，三层全换 33。V512 正反同中仅 8/44。P64 在留科花果转向 42/60，在新科物名仅 1/88。P64 仍可能编码花与果两词。新科只相对 P4464/4467，此批已用于选层。

**9998 与反例。** V512 后只恢复末位 9998，花果完整转向 115→61/144，留科子集 45→27/60，新科 40→34/88。新科先名减少 2/52，先部位减少 4/36，预设各降 5 个百分点未同时达标。Galium verum 先名时 V512 使分差朝白色移动 7.4，仍答黄色。[花果扣除与交叉检验](tests/gpt5/result/p4472/parts/local/pairs.csv)只看首选。留科花果 13 物种 60 方向，P64 命中 42，三层各取[前 8 名](tests/gpt5/result/p4472/rank/local/top.json)命中 36。B5 第 3274 号单独只中 1，从 P64 扣它却降至 28。扣 B5、B9、B11 整组分别余 12、21、39。P64 后恢复 9998 余 25，仅把 P64 引起的 9998 移到基线为 7，等强度 9999 对照分别 43、0。损失投影 0.227，孤立作用 0.185，交互 0.041 [−0.001,0.082]。支持这条路径上的条件作用，未证明超加性或独占存储。Coffee 先部位题见原行 236、237，部位出现时看不到后面的物名。

**保护与下一步。** [预先风险清单](tests/gpt5/result/p4472/causal/local/predictions.json)前 100 覆盖同色首步受损 28/64，持平原分差，低于旧 B5 漂移 34/64。V512 直接扰动同色题损 64/394，恢复 9998 后 50/394。没有证明单事实可改。复用[校验入口](tests/gpt5/p4472_verify.py)、`native/local/{5,9,11}_{x,g,u,z,dot,col}.npy`、`rank/local/rank*.npz`、`causal/local/units.npy`。不复跑整层、V512 或旧名单。只给当前题，从原生活动选物名与部位单元，按别名及科属隔离，在新材料预报同色风险，检验能否分开身份和颜色例外。P4471 混合材料与 P4463 保护门未过，保留同色两副本双向、重载和非色保护要求，暂不写权重。

## 35. P4473 · 单题选列能否跨名称、保护邻居

**2026-12-19 02:49　Qwen3-14B 已暴露样本。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3698)与[本机核验](tests/gpt5/result/p4473/completion.json)。九份只读查重，跳过登记、上传和归档。旧入口 panel 因 P4470 历史清单后来新增两个文件停在运行前。改用 [material](tests/gpt5/p4473_material.py) 对照旧 575 项、复原原计划。原样本无变动。AGENTS 第 17、18 条保持。

**单题选列。** [材料](tests/gpt5/result/p4473/material/local/material.json)含 326 种 876 题，训练科以外 202 种组成 101 对同色植物。每种仅用一道基准花题，在 B5、B9、B11 按物名词元偏离训练均值的标准化写入峰值各选 64 个单元。对所有位置和生成步用相同名单。按题比较自身与切换同色邻居名单的[首步](tests/gpt5/result/p4473/knock/local/pairs.csv)和[完整词损伤](tests/gpt5/result/p4473/words/local/pairs.csv)。基准 60 比 25，换序 34 比 11，无共享词元别名 8 比 6，果实 5 比 2（仅 15 种）。恢复 9998 后基准从 60 降到 50。只有 5/101 对满足两方向都损自身且保邻居，未指定新颜色。误伤 25/202 高于 5% 门。[事前预报](tests/gpt5/result/p4473/keys/local/forecasts.json)前 50 抓住 17/25，基线 14/25。不能当无损保证。

**同一颜色下的别名。** [四名称配对](tests/gpt5/result/p4473/alias/local/pairs.csv)40 对同色物种，两种配法之间无共享物名词元。平均嵌入正确 27，hs[33] 末位 37，B34 全乘积 38，B34 前 64 个 35，9998 单独 10，另有 21 次平局。[原模型首步](tests/gpt5/result/p4473/late/local/pairs.csv)中 B34 跨别名名单损伤 16/160，同色另一物种名单 15/160，未能选择性转移。

**9998 定位。** [复核](tests/gpt5/result/p4473/unit/local/pairs.csv)发现全句清零和只清零末位各损 63/160，清零前文损 0。末位清零白花 62/84、其余 1/76。等剂量邻列、错向损 1 和 2，换成训练科均值损 13，同色物种值损 3。Coffee 与 Coffea arabica 都仍答白色。按原生乘积缩放[单一白色方向](tests/gpt5/result/p4473/bias/local/pairs.csv)解释 67.92% 的去均值颜色分数变化，未达 75% 门。缩放 11 色向量为 79.76%。仅限这批首步读出。保留为共享颜色作用对照。

**下一步。** 依次读 [p4473_verify.py](tests/gpt5/p4473_verify.py)、[单元复核](tests/gpt5/p4473_verify_unit.py)与[基线复核](tests/gpt5/p4473_verify_bias.py)。优先复用 keys/local 的单元和能量、alias/local 的双侧对照、late/local 的列号和逐题结果以及三批 main_hs 与 main_B34 原场。沿 hs[12] 至 hs[25]、hs[33] 寻找跨名称且能区分同色个体的权重连接，先预测单物相关的剩余分差与损伤，再在新科按部位做同剂量救援。不要重跑早层 S64 和 B34 名单，或把旧观测改作确认。不再把改坏原答案作为定向成功。保留 P4471 混合材料门、P4463 保护门和同色双副本重载要求，未过门不作权重编辑。

## 36. P4474 · 跨名复原的有效范围与同属反例

**2026-12-19 03:10　Qwen3-14B 本机开发分析。** [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3844)、[前三项复核](tests/gpt5/result/p4474/verification.json)与[总核验](tests/gpt5/result/p4474/completion.json)。六次只读查重，跳过登记、上传和归档。沿用 326 物种 876 个已暴露正确题，未增加独立生物学事实。AGENTS 第 17、18 条未变。全程只动激活，不改权重。

**怎样从两种名称得到同一颜色反应。** 复用 40 对同色双名称的 160 问。hs[33] 物种差向量的跨名余弦均值 0.45068，[有符号分解](tests/gpt5/result/p4474/native/local/pairs.csv)中 B25–32 注意力 0.13802、MLP 0.30570。只说明最终对齐的来源。每折排除两科选 8 头或 1,024 个单元，以另一名称类型训练，[预报同色物种的 11 色分差](tests/gpt5/result/p4474/forecast/local/pairs.csv)相对零差减少 18.0% 或 19.4% 平方误差，强度对照 18.2% 或 20.1%。没有可靠误伤预测。B30/H5、B28/H6、B30/U5711、B31/U2063 仅为集合中的候选。

**干预与反例。** [联合名单](tests/gpt5/result/p4474/rescue/local/pairs.csv)在问题末位把两物取中点，再按输出列投影等剂量写回另一种名称的物种半差。正向恢复 38.24% 的去均值 11 色平方偏差，原色领先量只恢复 15.10%，B34/U9998 为 −4.79%。中点与正向首选损伤 2 和 3/160。复原连续分数不能据此宣称精确编辑。[同属 19 对反转](tests/gpt5/result/p4474/address/local/robust.json)。再固定 32 种的 8 组，每种配一名同属与两名异属同色对象。[全量同属 −44.48%、异属 51.38%](tests/gpt5/result/p4474/recover/local/conclusion.json)，仅 5/8 组方向一致，未达 6/8。半量同属 5.89% 未过，四分之一 10.52% 只作候选。genus 的层号偏移导致读出前停止，保留[原索引](tests/gpt5/result/p4474/genus/local/index.json)，[recover](tests/gpt5/p4474_recover.py) 用已存 hs[36] 与重算自然前缀恢复，首步对照逐位一致。勿重跑 genus。

**定位和停做。** [单名称定位](tests/gpt5/result/p4474/address/local/pairs.csv)要求召回同物全部花题且不触其余 876 题库中的禁例。hs[33] 单键双向 0/40，允许按目标事后挑阈值最多 8/40。B31 白化乘积双键 13/40，48/87 物种会误触同色对象。双键已给出别名，只查末位。保留 P4471、P4463 材料与保护门、同色双副本和重载要求。

**下一步。** 先读 [p4474_verify.py](tests/gpt5/p4474_verify.py) 与 [复核脚本](tests/gpt5/p4474_verify_control.py)，复用 `native/local/prefix12.npy`、B12–32 末位原生 A/M、`forecast/local/index.npz`、两套剂量与逐题分数。不要重复此批名字的全层配对、逐剂量搜索。优先独立同属材料，分开词干、属均值和部位条件，匹配原始分差与绝对注入量。对同属同色及异色、同物不同部位的剩余分差做跨科预报及单头单元交叉扣除与复原。先验证单题可以排除最相似的误触对象，再评估整条事实的参数编辑。

## 37. P4475 · 同属不同花色能否指向单个物体

**2026-12-19 03:34　本机 Qwen3-14B，两个阶段目标均未闭合。** [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L3958)及[六项运行与总核验](tests/gpt5/result/p4475/verification.json)。按用户要求跳过中心登记、上传、归档，仅运行前只读查重。AGENTS 第 17、18 条沿用。GPU 只做自然回答与临时干预，未改权重。

**已测范围。** [材料](tests/gpt5/result/p4475/panel/local/pool.json)来自 Katori 与 Oguro 物种表，多来源花色一致，历史检索排除本地已问的学名，不能保证物种、词根或预训练未见。固定属名、分词长度、花部位和模板。964 个双名共 1,928 问，试跑按 8 个属隔离，实际 12 对。主批 [同属异色 358 对](tests/gpt5/result/p4475/natural/local/pairs.csv)两种顺序都成对答对仅 8 对，同色 67/112。P4474 提名科外 266 对 × 2 顺序中，[资料分配相对颠倒分配](tests/gpt5/result/p4475/forecast/local/conclusion.json)的首步色组分数 323/532 占优，396/532 两题却选同色。完整词成对正确 18，恰好颠倒 10，p=0.136。科外参照中两物种加词均无同前五字母时 [41/70](tests/gpt5/result/p4475/stem/local/conclusion.json)，区间跨半。学名线索仍待排除。

**候选作用。** 留整科、反顺序训练，预报提名科外 11 色分差，相对零差减少的平方误差为物名嵌入均值 −11.26%，hs[28] 末位 57.95%，hs[32] 73.22%，B28/H6 和 B30/H5 两头 48.22%，相邻头 47.28%。两头预测 B34/U9998 差为 67.01%。[交换、恢复与部位对照](tests/gpt5/result/p4475/causal/local/pairs.csv)只有 12 和 6 属自然答对，未达每序 20 属。36 个合格方向换两头，向对方颜色移动的斜率 0.12068，错位 0.00731。只换变化词元的 K、V、KV 为 0.03852、0.08556、0.11437。恢复 9998 的乘积后总体斜率下降 0.01551，含白 0.05199，其余 0.00069。L12 的 Allium tuberosum 白→紫→白，反向不转。L56 的 Salvia castanea 紫→红，恢复后仍红。[逐题反例](tests/gpt5/result/p4475/causal/local/case_results.jsonl)限制“9998 统一控制单物知识”的解释。

**保护与停做。** 两头仅 6/36 首选转向，双向同时转向 0/18，天然同色互换损伤 3/294，风险预测与原领先量打平。旧同物花果两头 0/48、直接换 9998 为 15/48。原始注入量不等，[固定长度正反向](tests/gpt5/result/p4475/dose/local/conclusion.json)再匹配含白和天然分差后仅 6 组，未达 12。以上仅作探索，不能据此宣称物名专用、白色专属、精确修改或百万容量。

**下一步。** 从 [p4475_verify.py](tests/gpt5/p4475_verify.py) 恢复，保留 natural/local 下 41 个层位四位置、main_prefix.npy、全词表和生成词，forecast 的折和预测、causal 的各层投影和 dose 的定长对照。勿重跑同批学名或在 12 对上再调层与剂量。先按独立资料与双名称补齐同属异色、同色及同物花果，按科、属、词根留出，匹配颜色组合和初始难度，同时预报换名、扣除及恢复。先满足自然成对答对与强度匹配门，再验证能否只选一条事实。权重编辑仍保留同色双副本、统一调分、重载和改写问法及保护集验收。

## 38. 历史提问库（research/MainAnalysis）梳理 · 战略性问题清单

**2026-12-19 03:50**　[提问汇总](research/MainAnalysis/提问汇总.md)（222 条，2026-05-16 至 12-19）分类梳理后的留存清单。完整分类见当日对话；此处只保留对后续阶段仍有约束力的条目。

### 已被实验闭合的问题（引用结论，勿重开）

| 提问（日期） | 闭合结论 |
|---|---|
| 相对编码 vs 固定编码（05-23 等） | 已证：相对编码=九定律之首（AX2），概念=关系网络位置 |
| 词嵌入是钥匙、只读（05-24/06-21/12-19） | P4464：不改嵌入行则全模型逐位不变；P4470 桥实验：嵌入差须经 8–12 层重组才可读（hs[0] 投影 0.128<随机 0.213） |
| 词嵌入是否带物体颜色（12-18） | P4465：典型色先验少量存在（净效应 0.039），嵌入行不是颜色事实的存储地址 |
| 百万物体颜色如何存储（12-13/12-19） | 键（嵌入行）×共用值轴（加性主效应 69.9%，交互仅 2.79%）×动态读取链（V 主导 0.922、B28/H6 物名线、B25-28 部位线、9998 汇合）；单元逐题动态组装，无固定班底（P4413/P4469/P4472/P4473） |
| 单条事实能否精确修改（12-17） | P4466 证书：目标键可由保护键线性组合（Σ|c|≈1.02）时局部低干扰编辑数学上无解（误伤≥目标 97.6%）；P4473：早层名单有选择性但跨别名失效、晚层名单认得出但无选择性 |
| 闭合优先还是图谱优先（06-28~08-01 反复） | 已裁决：先图谱后闭合；闭合指标不作为阶段门（第 17/18 条沿用） |
| 差分方法的局限（09-28） | 已确认：差分只见差异不见共有关联；补充质心轴/指纹/剂量装置 |
| 推理 vs 知识网络优先（12-18） | 已裁决：第一阶段集中知识网络，推理线冻结 |

### 仍开放、值得继续研究的问题

| 问题（日期） | 现状与入口 |
|---|---|
| 生成条件谓词 σ 的函数形式（12-08 G 空档） | 台账最大空档；G 通道（C17b）为入口 |
| 最小作用量/不变量（12-16） | M3 第一步约束组（C1-C8）已交付，BP 盲预测未验证 |
| 新数学结构/群论式突破（05-16/12-18） | M1 v2 公理体系已建（九公理四闭合），"为什么是这个值"零推导 |
| "百万"容量实测（12-13 前提） | 零实测；F1 覆盖曲线普查（行为级、便宜）为入口 |
| 可塑性原理：编码机制→可塑性（06-07/12-08） | 长期目标；当前全部结论限于冻结权重推理 |
| 生成步动力学公理化（06-23 自回归态） | 双命运/方向竞争已测到，未写入公理体系 |
| 注意力如何实现知识/推理/语法三能力（11-01） | 头级起点已有（H6 物名线/B25-28 部位线分线路），大问题未闭合 |
| 泛化递归×上下文的结合机制（12-06） | goodfire 结构与注意力上下文结合机制未测 |
| 跨域推广：视觉/听觉/脉冲网络（05-25/05-31） | 未启动；语言线闭合后再议 |

### 战略原则（多轮提问反复验证、必须延续）

1. **先图谱后闭合**（07-03→08-11 反复确立）：局部特征→无法闭合的死循环已被历史证明；唯一可行=热力图/图谱式全局扫描。
2. **两个图谱的关联机制是主问题**（08-31 关键条）：外部语言族图谱×内部响应图谱×关联机制，三者缺一不可。
3. **条件化齿轮组**（09-01）：单坐标是物理齿，语义功能属多坐标条件化齿轮组——已被单元级动态组装（P4472）证实。
4. **词嵌入=指纹/键**（05-24→12-19 贯穿）：身份键在嵌入行、内容在共享权重、绑定=动态读取行为。
5. **事前预测先于干预**（P4465 确立）：先算后改、误伤预报先行、材料过门后才做参数级编辑。

## 39. P4476 · 同属双名称、同物花果与 B34 第 9998 单元

**2026-12-19 03:58　GPT5 线本机 Qwen3-14B。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4056)、[六项复核](tests/gpt5/result/p4476/verification.json)与[定位补查及总核验](tests/gpt5/result/p4476/completion.json)。七项均只读查重，跳过中心登记、上传与归档。未改权重。AGENTS 第 17、18 条不变。第 38 节为历史提问整理，其中不同线路同号结论须回到各自原件，不替代本节实测范围。

**新材料和停止条件。** 新增 [NHM 文献性状表](tests/gpt5/result/p4476/source/source.json)，核对 USDA 与既有 Katori/Oguro、NCSU 资料。[4,366 个候选](tests/gpt5/result/p4476/inventory/local/pairs.csv)中多项记录同意且两类名称各自等长的同属异色仅 4 属，花果均多项且异色仅 2 属，未过正式门。单来源只作模型反应开发。新测 392 种、216 属、1,728 问，主批 1,664 问。[严格八问全对](tests/gpt5/result/p4476/natural/local/pairs.csv)异色 0/124、同色 10/46、花果 2/38。花果的两个成功例全为白花红果，恒用这条规则能中 7/38。勿据此推断个例存储。

**能配对到什么程度。** 同属异色[只换顺序复用 11 色分差](tests/gpt5/result/p4476/separate/local/pairs.csv)相对零差减少平方误差 91.31%，换名保序为 −69.74%。花果按其他科均值已有 59.00%，引入配对别名拟合后 70.65%。[第 32 层检索](tests/gpt5/result/p4476/identity/local/pairs.csv)给两物两名联合配对 260/340，单题从 340 个候选找正确异名，507/1,360 排第一，930/1,360 进前五。八个方向都排第一仅 2/170，同色 0/46。S138 两种白花八问全对，联合配对正确，第一种学名查俗名排第 10、9。此为外部余弦检索，不是内部算法证明。

**头和单元。** [旧题预测](tests/gpt5/result/p4476/forecast/local/conclusion.json)先于[主批 24 条件首步干预](tests/gpt5/result/p4476/causal/local/conclusion.json)，保留答错题。异色 992 问中换 B28/H6、B30/H5 后朝对方天然 11 色分数移动的斜率 0.1900，错位 0.0024。异名反序匹配剂量，正向比反向多 0.0741，按属区间 0.0360–0.1114。恢复 9998 下降 0.02094，低于 0.03。异名预测干预量失败，同名 31.33% 对简单缩放 30.91%。H 在同色原答对 203 问中损坏 7 个首选。与 P4475 筛后标量定义不同。花果换 9998 的斜率 0.2016，单换上投影 0.1945，门 −0.0003。[冻结后续写入的单列估算](tests/gpt5/result/p4476/readout/local/pairs.csv)在花果减少平方误差 85.00%，同属异色 57.66%，主组超白色基线 2.44 点未过门。S184 学名果题换花题的 9998 使红变白，俗名仍红。

**恢复入口。** [p4476_verify.py](tests/gpt5/p4476_verify.py)、[p4476_complete.py](tests/gpt5/p4476_complete.py)。复用 natural/local 的四位置全层、main_prefix.npy、全词表，forecast 的 before.npz 与 danger.npz、causal 的原生头和单元及分数、identity 的 cos.npz 和逐题排名。下一阶段先分开首位误配与前五落空，冻结不借助答案的近邻重排和误伤预报，留出新的科与词根。扩充非白花、非红果和同属少数色，旧题不当新盲测。单条定位和保护通过前不动参数，保留同色双副本同目标色、统一调分、重载、改写和全保护集验收。

## 40. P4477 · 名称混淆、两头干预与第 9998 单元的局部保护

**2026-12-19 04:19　GPT5，Qwen3-14B。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4149)、[七项清单](tests/gpt5/result/p4477/verification.json)、[核验入口](tests/gpt5/p4477_verify.py)。均只读查重，跳过登记、上传、归档。两次 CUDA 串行，未改权重。第 17、18 条不变。保留 P4476 结果，下面的“新”相对于其问题集合。

**复用与新材料。** P4476 [旧场分解](tests/gpt5/result/p4477/rank/local/conclusion.json)里正确名称排 2–5 时，279/423 败给同属，排五名外仅 38/430。旧题选定第 32 层白化与局部密度校正，换新属和种加词前五字符。试跑 8 属，主批 170 属、340 种、1,360 问，允许两物不等长。[严格自然答对](tests/gpt5/result/p4477/natural/local/pairs.csv)587/1360，异色组整组 0/85，同色组 25/85。仅 5 组都有多项来源，不能估百万容量。[外部首位](tests/gpt5/result/p4477/natural/local/ranking.csv)367→466，净增 7.28 点，按科区间 4.57–9.44。整组 3→10/170，同色 2→6/85。新科且无共同词元或三字母片段 58→54/192。总体有改善，未过定位门，勿等同模型内检索。

**事前预测和干预。** [预测](tests/gpt5/result/p4477/predict/local/index.json)早于[九条件](tests/gpt5/result/p4477/causal/local/conclusion.json)。末位两头 B28/H6 和 B30/H5 换成各自问法均值，异名首位 466→363。对错位、等强邻头多降 6.25、4.49 点，总体未过双 5 点门。172 次失去首位中，直接写入预报错到谁 78 次，按原第二名 58 次，新科优势不稳。颜色风险高四分之一里命中 188/252 次首选变化，简单缩放 189 次。两头干预使 81 个原严格正确首选丢失，只恢复 B34/U9998 救回 33 个、无新增此类损失。对 11 色干预向量的恢复投影 9.23%。只判首步。

**定位和外溢。** [T155](tests/gpt5/result/p4477/address/local/cases.csv) 的 souari nut 原答黄，两头干预变白，恢复 9998 回黄。跨名反序局部响应目标 0.747、同属 0.704。由同一视图所有 B34 末位输入求最小范数对偶，训练表可精确分开，要求测试目标 ≥0.50 且其余 339 种绝对值 ≤0.10，[只换序、只换名、两者都换](tests/gpt5/result/p4477/address/local/pairs.csv)分别 443、2、1/1360。跨名反序同色 0/680。[同预算双表](tests/gpt5/result/p4477/two/local/pairs.csv)给定真实双名称时 1320/1360 个方向目标达标，却只有 62 个同时保护其余物种。[四向合并](tests/gpt5/result/p4477/protect/local/pairs.csv)给定别名 9/340 种、自动 6/340 种，同色对两物全过 1/85 和 0/85。去试跑属 32 条问序差后仍是 9 和 6 种。仅局部连续响应，未改参数或完成重载。

**恢复入口。** 复用 natural/local 的 main_address.npz、main_hs32.npy、main_prefix.npy，predict 的 locked.npz、causal 的 lookup.npy 和 block34.npz，address 的 transfer.npz、two 的 cross.npz、protect 的 conditions.npz。运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4477_verify.py 可复核。停止重复单行最小范数和只换问序。先在分开的旧科和新科上比较最坏外溢最小化与早层条件组合，盲报超过 10% 的首个邻居，新增问法及双部位资料。通过定位和保护后才做同色双副本、同一目标色、统一调分、重载改写及全保护验收。

## 41. P4478 · 只动一个物种的花色，最坏干扰下界与两批新问法

**2026-12-19 04:46　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4227)、[八项清单](tests/gpt5/result/p4478/verification.json)、[核验入口](tests/gpt5/p4478_verify.py)。逐项只读查重，跳过中心登记、上传与归档。两次 CUDA 串行合计 4,424 问，460 种，后一次复用其中 186 种。未改权重。第 17、18 条不变。所有数字仅适用于对应的外部读出、固定输入或自然行为。

**第 9998 单元与预算。** [取 B34 上投影固定输入乘 SiLU 门控](tests/gpt5/result/p4478/fit/local/pairs.csv)，P4477 的 1,360 旧行可插值。训练最坏响应限 0.10 时，所需长度中位比例为旧零干扰解的 0.539。换措辞后，给定别名时，同预算简单基线与优化法的其他花题最坏响应中位数 0.579 和 0.296，仍均 0/340 通过全花题保护，长方向 9/340，加果题后为 0。预报首个越线物种命中 82/340，与输入相似度持平。[揭示全部 4,912 行再拟合](tests/gpt5/result/p4478/frontier/local/pairs.csv)，旧 0.10 最小长度预算下 340/340 均不可行，所需长度比值中位 1.217。用旧零干扰长度预算则 339/340 可行，例外 Callistemon phoeniceus。后者只说明事后可拟合。

**外部定位。** [新指令](tests/gpt5/result/p4478/fresh/local/pairs.csv)主名单花题 580/1360，四问全对 79/340，新旧八问全对 73/340。每个方向另须保护 3,548 问。[预先冻结的连续乘积](tests/gpt5/result/p4478/transfer/local/pairs.csv)在给定、自动别名组分别 21、8/340，自动同色整对 0/85。[事后阈值规则](tests/gpt5/result/p4478/threshold/local/pairs.csv)要求 hs28 部位、hs30 物种及 B34 门控输入三项各 ≥0.50，分别 291、101/340。自动匹配对 113 种中 101 种通过，错配 227 种全败。部位首批 3552 问都分对，仍有 1060/1776 果题部位分数超过 0.10。

**固定规则换整句。** [85 对同色近邻](tests/gpt5/result/p4478/sentence/local/pairs.csv)每个方向排除 678 问。给定与自动别名单看整句通过 44、5 对，两批都过 32、5 对。自动在第一批仅 9 对通过，交集上限 9，早已低于 22 对门。部位漏花 0，误判 21 条果题。十问双方均答对花色的仅 9 对，自动两批通过仅 1 对，为 Ligustrum obtusifolium 和 L. quihoui，两者果色均缺参考。用于开发，不能再当独立确认。[等维未门控输入替换](tests/gpt5/result/p4478/control/local/pairs.csv)后两批均过仍为 32、5 对。改用一一指派自动组升到 9 对，整句单体从 42 降到 37/170。第 9998 单元在 P4477 中救回 33/81 次首选的证据保留，尚无特异物种地址证据。

**恢复入口。** 复用 fit 的 Z.npy、L30.npy、dual.npz，lock 的 part.npz、risks.npz，fresh 和 sentence 的 main_address.npz 与 main_hs*.npy，frontier 的 solution.npz、control 的 X.npy 和 mapping.npz。各自位于 tests/gpt5/result/p4478/阶段/local。整句保存物名末和答案前两个位置，以 pos 为准。运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4478_verify.py 复核。D 盘约余 22.3 GiB，留足 20 GiB 后优先复用旧场。停止旧题无约束插值、扫阈值和重复采同句。下一步按科划分，先预测具体错配对象和果题误触，再用有双部位参考的新实体、新句式检验物名位置到答题位置的注意力与门控路径。达标后才做同色双副本同目标色、统一调分、重载改问及保护验收。

## 42. P4479 · 物名与部位的读入，第 9998 单元的因果作用和预测边界

**2026-12-19 05:08　GPT5，Qwen3-14B。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4349)、[七项清单](tests/gpt5/result/p4479/verification_all.json)、[复核入口](tests/gpt5/p4479_verify_all.py)。三次 CUDA 串行，补缺失的前缀和 QKV，做 34 条件真实干预，重放末层。旧材料，新干预，无新增物种或权重修改。只读查重，按用户要求跳过中心登记、上传和归档。第 17、18 条不变。

**定位。** [按科留出](tests/gpt5/result/p4479/trace/local/pairs.csv)中，340 种的学名找俗名首位命中，旧问法 hs32WD 为 113，新问法 125，加嵌入及字符 138，多层加花果差 131。多层拒绝全部 64 个缺候选物种，但有候选也只接受 20 个。整句 hs28 部位分数用 16 个平衡试跑物种重定中心，错误从 21 个果误判降为花果各 1 个。[两批共同选择](tests/gpt5/result/p4479/joint/local/pairs.csv)给定别名从 32 升到 42/85 对，旧自动由 5 到 8，简单组合按折一一指派加校准 15/85，十问稳定子集仅 4/9。仍是旧场外部判别，不能当作编辑。

**物名和部位的真实干预。** [整句来源](tests/gpt5/result/p4479/paths/local/pairs.csv)中 B28/H6、B30/H5 物名权重均值为 88.3%、54.8%。[阻断两头物名 V](tests/gpt5/result/p4479/causal/local/pairs.csv)，有利的给定别名 X 读出 615→563/680，邻头等强对照 566，未达身份特异门。替换同物另一部位的物名处 KV，向花果自然差移动 1.32%，替换部位词处 0.20%，净差未达 5 点。176 条原严格答对的花题损失 12 个正确首选，恢复 9998 救回 3 个，同时新增 1 个损失。Deinandra conjugens 学名黄→白→黄，俗名 Otay tarweed 始终黄。两种白花女贞仍白。恢复投影比等强错位多 8.52 点，按科区间 6.51 至 10.66 点。上投影单独恢复为 8.64%，门控单独恢复 1.19%。仅首步，不等于完整事实地址。

**预测。** [事前预报](tests/gpt5/result/p4479/predict/local/cases.csv)对 55 次错认命中 25 次，原第二名 29 次。第 9998 乘积差的代数分解中，上投影项占投影的 88.61%。[以新整句阻断拟合、旧异色 85 属复算](tests/gpt5/result/p4479/cross/local/pairs.csv)，预测 11 色恢复向量的 R 为固定白色 −0.065，实测 Δz 调白 0.639、共享向量 0.726，改用预报 Δz 仅 0.263。FP64 连续重建 0.936 低于 0.95，保留失败。[原生 BF16](tests/gpt5/result/p4479/native/local/pairs.csv)重放 40,800 字段逐位一致，真实下投影列近似 R=0.759，错位 0.115，同色组原列只有 0.502。未独立盲测。

**恢复入口。** 复用 tests/gpt5/result/p4479 下 trace/local 的 features.npz、trajectory.npy、organ.npz，paths/local 的 prefix.npy 和 qkv28、qkv30，predict/local 的 locked.npz，causal/local 的 block28、30、34、identity.npy 和 scores.npy。运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4479_verify_all.py。D 盘约余 21.4 GiB，保留 20 GiB 后优先复算。下一步冻结 B28 到 B34 的直接及中间写入、逐坐标上投影项，预测未见条件的 Δu、Δg、Δz、误认对象和颜色变化。不得把实测 B34 差当提前可用。停止重复旧题扫阈值、两头归零与既有恢复。另补缺别名、多别名、新科、花果双部位参考与同色稳定基线。达到自动选择和保护门后再做同色双副本持久编辑与重载。

## 43. P4480 · 从物名分段预报颜色变化，向上追到 B33 的单元

**2026-12-19 05:43　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4444)、[本地清单](tests/gpt5/result/p4480/verification.json)、[复核入口](tests/gpt5/p4480_verify.py)。复用 P4478 整句 170 种、85 对同属同花色、44 科、680 问。材料已见，留出新干预。只读查重，跳过中心登记、上传和归档。CUDA 串行四次完成，relay 因 17408/5120 重排错误在选单元前中断一次，relay2 原判据重跑，Δx 重放差为零。未改权重。第 17、18 条未变。

**封存预测和实际恢复。** 只在答题末位 B28/H6、B30/H5 分别遮蔽物名末词元或前段的 V。沿原生自然轨迹对末位逐层求导，含自键值。R=1−误差平方和/真实变化平方和。[与只看直接写入相比](tests/gpt5/result/p4480/causal/local/conclusion.json)，末片 B34/9998 的 u 由 0.402 升至 0.941，乘积 z 由 0.254 升至 0.934。前段 z 由 0.325 升至 0.943。11 色变化分别 0.906、0.905。[同对花题做差](tests/gpt5/result/p4480/review/local/conclusion.json)仍有 0.861、0.817。给定别名外部字典 615 条基线居首，失去首位 30、28 次，同时预警和报对竞争者 23、17 次，误报均为 0。旧整名复算联合 39/55，误报 1。

**[24 条件](tests/gpt5/result/p4480/causal/local/pairs.csv)。** 按预测输入变化乘上投影权重的绝对值选 128/5120 项，只在该行用实测差恢复，u 误差减少 53.55%、50.15%，最大权重对照 29.3%、28.5%。只恢复整个 9998 乘积，颜色回移投影比等强错位两段均多约 8.11 点。176 道原严格正确花题中，末片丢 2 救 0 新伤 1，前段丢 11 救 4 新伤 0。Deinandra conjugens 屏蔽 ens 前的物名后，z 预报 −32.266、实际 −32.25，学名黄→白，恢复乘积又黄，俗名和同色近邻学名始终黄。

**[B33 另 26 条件](tests/gpt5/result/p4480/bridge/local/conclusion.json)。** 同层按预测乘积变化乘 B34 上投影对它的梯度选单元。每题只恢复首选一个，预报 u 相对阻断的变化 R 为 0.886、0.922，对自然值的误差却只减少 0.97%、2.78%。选 32 个的效应能量未达激活基线两倍。限花题，另一名称选的 32 个相对同色近邻另一名称的能量优势按自选能量归一为 +1.9%、−3.2%，两段区间均跨零。不能认定物种地址。两轮合计 34,000 个条件首选，同机重判，非独立新题。

**恢复入口。** 复用 tests/gpt5/result/p4480 下 tangent/local/locked.npz、causal/local 的 block34、identity、scores，relay2/local/sets.npz、bridge/local 的 block33、block34、scores 和 review/local/pairs.csv。运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4480_verify.py。D 盘约余 21.36 GiB，保留 20 GiB。停止在本组扫层、扫阈值或把 310、8271 当专属地址。先查旧场，补新科、多别名、缺候选、花果均有参考的材料。接着从物名嵌入到 B28/B30 分开验证键选择与值写入，用同词形异物、异词形同物及剂量对照，封存跨名与同色近邻的定位及干扰预报。未通过自动定位、跨名和部位保护前，暂缓双副本持久编辑和重载。

## 44. P4481 · 物名输入行的传播、共享行的干扰和三名称检验

**2026-12-19 06:20　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4540)、[清单](tests/gpt5/result/p4481/verification.json)、[本地复算](tests/gpt5/p4481_verify.py)。只读查重，按用户要求跳过中心登记、上传与归档。六次 CUDA 串行。共八项完成，一项在重复校验失败，一项因父索引占位符未替换而运行前停止。未写权重。第 17、18 条不变。

**[从输入到两个头](tests/gpt5/result/p4481/pulse/local/conclusion.json)。** 旧组 170 种、85 对、680 问，各取一个差异词元向同属同色近邻的词元方向移动自身范数的 1/8、1/2。自然点逐层微分预报末位 B28/H6 的 R 分别 0.633、0.208，B30/H5 为 0.568、0.207，B34/9998 乘积为 0.461、0.147，11 色为 0.274、0.194。小幅通过，大幅 z 区间跨零。恢复两头消去颜色变化投影 35.2%、20.8%。孤立键、值的小剂量颜色预测仅 0.004、0.032。只恢复 9998 比等强错位多 2.80、4.68 点，均未达 5 点。原严格花题 176 个，大幅损失 6，恢复救 2 新伤 1。[第一块精度复核](tests/gpt5/result/p4481/precision/local/conclusion.json)小幅末位向量预测在 BF16 为 0.230、连续 FP32 为 0.977。不得推广到所有层。

**[固定输入行](tests/gpt5/result/p4481/exact/local/pairs.csv)。** 340 个目标方向，324 种不同改动，覆盖 3,426 个实际读者组合。大幅 24 个目标首选归类改变，其中仅 7 个从一种明确色变为另一色。24 个里同时影响其他物种 8 个、同物果题 9 个。两档均 0/340 跨名称共同换到同一新色、0/85 同色双向。threadleaf horsebrush 的 brush 向 orn 移半范数，花与果从黄变白，学名花题仍黄，另两株首选归色也变。只为敏感性检验，未进行指定新色的持久改写。share 两个重复对照失败，exact 复用封存向量，重算 198 个作业后 32 条对照两档逐位通过，后续以 exact 为准。

**[新组三名称](tests/gpt5/result/p4481/gallery/local/pairs.csv)。** 64 种主组、8 种试跑、16 种缺候选，共 232 问。主组仅两种来自旧问句未见科。三名称同一明确色 16/64，均与参考一致 9/64。俗名查接受名，嵌入均值 6、两头拼接 34、hs32 为 33。增加分类异名仍 33，分差超过 0.05 接对 26、接错 13，缺候选误接 7/16。未过门。余库 633 种中花果均有参考仅 2 种且同色。

**恢复入口。** 复用 tests/gpt5/result/p4481 下 source/local 的 rows 和 remaining，predict/local/locked.npz，pulse/local 的 block28、30、34、level 和 scores，exact/local 的 jobs、inputs 和 scores，gallery/local 两组 41 个原生边界和 similarity.npz，precision/local/gram.npy。运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4481_verify.py。D 盘约余 21.10 GiB，保留线 20 GiB，大采集前重新估算。下一步先在旧场比较多词元联合定位、词形和双头路径，预测具体误接与同词片干扰，另补多名称与花果异色可靠资料。停做旧组单行、9998 剂量和阈值扫描，保留统一调分与双副本重载验收待定位保护通过后执行。

## 45. P4482 · 同名时可复用的花果变化与跨名称失败

**2026-12-19 06:42　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4627)、[六项清单](tests/gpt5/result/p4482/complete.json)、[复算入口](tests/gpt5/p4482_final.py)。六项完成，四次 CUDA 串行。只读查重，按用户指令跳过中心登记、上传和归档。第 17、18 条未变。材料已见，新干预逐项冻结。无权重修改。

**[单侧预报](tests/gpt5/result/p4482/single/local/pairs.csv)。** 85 对同属同参考花色、170 种、44 科、680 问。每层从单物单名称来源部位的末位注意力写入，加上其余科平均花果写入差，重放 40 层归一化和 MLP。果→花、花→果的同属物种间 11 色分差 R=0.833、0.825，直接沿用 0.599、0.548，错位 0.605、0.550，换另一名称作来源 −0.649、−0.759。复现 284/328、242/320 个原有明确首色。交互 R=0.585、0.613。来源与目标在同一问法，供体按科排除。未证明植物学事实、跨问法稳定或身份位置。[双侧重建](tests/gpt5/result/p4482/shared/local/conclusion.json)用过两部位，异科部位替换 R=0.636，换物种项为异名 R=−0.267，不可与单侧预报混用。

**[原生干预](tests/gpt5/result/p4482/factor/local/pairs.csv)。** I=(A花−B花)−(A果−B果)。异花色 85 属冻结，9998 交互排名第一。去掉其乘积的交互，相对等强错位，输出交互投影下降 5.13 点，明确颜色互换仅 3/680。自身交互投影约 79.86% 来自上投影已有差异，直接主效应相乘仅 8.07%。前 128 单元净作用 33.63 点，最强激活组 33.62 点，未证实专用地址。Miami mist 花题白→粉，学名仍蓝，参考紫。[末位清除](tests/gpt5/result/p4482/reset/local/pairs.csv)在 hs24、28、32、35 分别净降 3.8、16.8、50.3、75.7 点。hs32 清除后，冻结后续注意力并去掉其交互，仍保留 37.87% 原方向投影。其他位置未清除。

**[优先处理别名](tests/gpt5/result/p4482/alias/local/conclusion.json)。** 换问法保留名称交互方向匹配 80/85，再换名仅 41/85。170 选一，俗名找学名，均值嵌入 12，hs28 全词元 34，双头 44，hs32 末位 53。2,746 个共享行额外读者按风险取前四分之一，双头读入量预警弱于首二名间隔。停止旧组扫层、剂量、单行与相同匹配法。先在旧场隔科比较别名漏接、同色误认与词形，再独立固定跨科部位差，跨句式和新科检验单侧预报。补可靠多名称、花果异色材料。定位及保护通过后再做同色双副本、统一调分对照与重载。

**恢复入口。** .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4482_final.py。复用 tests/gpt5/result/p4482 下 lock/local 的 locked.npz、alias/local 的 similarity 和 risk、factor/local 的 parts 和 dose、reset/local 的 energy、shared 与 single 下的 donors、power、scores 和 z。总清单 SHA-256 4325e87f38484c7c0ae39415b0aa19e3015a2a1a6f39fdff69c7d924120035ae。本地同机核验，D 盘余约 21.08 GiB，保留 20 GiB。

## 46. P4483 · 浅层到中层的功能分段与颜色机制检验方案

**2026-12-19 06:48　GPT5。** [方案和判据](research/gpt5/docs/AGI_GPT5_MEMO.md#L4698)。用户明确层号仅为示例。只复核历史与文献，未新增实验、查重或归档。第 17、18 条未变。通用语言能力是共享机制假说的背景，不能由颜色任务证实，不做推理、翻译和其他能力测试。

**两个不能混用的结果。** [P4471](tests/gpt5/result/p4471/words/local/pairs.csv) 在物名整段替换 B5–12 MLP 输出，新科颜色转向 64/88，注意力输出 14/88，按当时限定审计使用。[P4482](tests/gpt5/p4482_reset.py) 只清答案位物种×部位项，其他位置可再读。两者相容。P4482 单侧预报采用全部层的来源注意力轨迹，不能作浅层已能独立预测的证据。

**恢复次序。** 先从 P4478 fresh 的物名末位、部位末位、两者之后、答案前和 sentence 的两个实际位置入手，复用 P4470、4474、4479 对应原场。在开发科比较跨名定位、只用当时状态对后段的预测增量与可复原因果作用，按稳定变化确定候选区段。旧材料物名先出现时已提示“颜色”。补中性物名前缀后才分叉问花或果的对照，与提前给颜色任务及提前给部位做比较。隔科、隔问法、双向换名，控制同属同色、共享词片、长度和首选分差。

**停做与判决。** 冻结物名位置早层候选与后段读取边，分开 QK 选择、V/O 内容，交叉干预并恢复。独立预报时禁用目标后续状态、答案和完整写入轨迹。仅能读出、仅能改变单名结果或未胜基线，都不能升级为可编辑地址。继续保留 9998 作为监测与对照。停止旧组扫层、扫剂量和单行名单重跑，保护不通过不升级到持久改写。

## 47. P4484 · 物名尚未见颜色任务时的预测与条件读取

**2026-12-19 07:07　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4753)、[总清单](tests/gpt5/result/p4484/verification.json)、[复核入口](tests/gpt5/p4484_verify.py)。五项完成，map 原负控失败保留，GPU 三次串行。按要求只读查重，跳过登记、上传和归档。第 17、18 条未变。未改权重。

**[开发与新问法](tests/gpt5/result/p4484/prefix/local/pairs.csv)。** 旧网格 40 科 47 个异花色对开发，44 科 85 个同花色对检验，物种已见。开发侧按三边界平均分选出 hs[15]，候选增量段 B2–4，开发单点 R=−0.009，不能定性为语义分界。旧检验同名 R=0.080。新问法 256 试跑、2,720 主组。预报同一中性目标的物种间颜色分差，两个中性标题 0.0775、0.0769，提前给颜色 0.0738，再给部位 0.0723。原中性换来源名 −0.176。均未过 0.10。首个中性组预报 9998 乘积 0.099，区间跨零。不能由此排除其他位置和非线性。

**[数值对照](tests/gpt5/result/p4484/pad/local/conclusion.json)。** 旧 PN 部位相同文本前缀在物理列不同时 hs[2] 出现数值差，align 保留同补齐逐位门，排除 PN 部位视图。物名前置的花果对在物名末位 41 个边界均逐位相同。去除后缀 528 条同列重放全等，统一起始位置重算预测 R=0.0783。禁止将补齐差当未来信息。

**[因果路径](tests/gpt5/result/p4484/route/local/conclusion.json)。** 中性 680 题，B2–4 物名末词元各抑制 128 个乘积，损失比错位多 7.85 点，较强激活组少 0.71 点，早层名单未胜。B28/H6、B30/H5 末位恢复物名 K、V、KV 各恢复受扰分差投影 2.56%、15.40%、24.81%，加 9998 为 29.23%。四格阻断净 19.43 点。强激活、错位扰动也可恢复 25.29%、24.47%。[逐题救援](tests/gpt5/result/p4484/transfer/local/pairs.csv)原符参考花题 207 问中损 28，KV 救 18，再加 9998 共救 22。全组 154 个首选变化中联合救 52、新损 7。cliff bottlebrush 红→粉，恢复 V 回红，单独 9998 仍粉。KV 跨名称恢复方向仅 39/85，未过身份检验。

**恢复入口。** .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4484_verify.py。复用 tests/gpt5/result/p4484 的 align/local 下 map、predictions 和 parity，prefix/local 的 main_name、main_raw，route/local 的 block2–4、14、28、30、34 与 scores，pad/local 的 aligned，transfer/local 逐题风险。停止同一末词元岭回归扫层、原三块抑制、9998 剂量重跑。先用 P4479 全段与 P4481 词片对照，预报物名全段到两头的键值作用、查询端变化和同属误触，独立跨科换问法确认。超出强激活与首二名间隔基线后才升级编辑。D 盘约 21.04 GiB，保留 20 GiB，运行器另查 1 GiB。

## 48. P4485 · 整段物名可跨问序读入，异名尚不能选中同色个体

**2026-12-19 07:29　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4808)、[总清单](tests/gpt5/result/p4485/complete.json)、[同机复算](tests/gpt5/p4485_final.py)。只读查重，按用户指令跳过中心登记、上传和归档。六项完成，三次 CUDA 串行，未写权重。第 17、18 条不变。沿用 P4478 已见植物，新增干预条件。以下百分比为受损分差方向的投影，非成功率。

**[整名读入](tests/gpt5/result/p4485/read/local/conclusion.json)。** P4479/P4480 旧句预报中性题双头遮挡物名值后的物种分差变化，680 问 R=0.390，改用异名 −0.990。预报前段或末片影响较大，旧阻断 643/680，仅按加权值长度 642/680。花果两题在 B28/H6、B30/H5 的全部物名 K、V 逐位一致。换另一部位查询，物名内部条件值吻合。但只换条件值、查询、整头输出，仅向另一部位的物种交互移动 1.20%、1.73%、2.27%。

**[浅层与 9998](tests/gpt5/result/p4485/span/local/pairs.csv)。** B2–4 每个物名词片每层抑制 128 个乘积，末片、其余、整段分别损失原分差投影 26.85%、34.37%、59.24%，强激活 58.87%。恢复物名 KV、再加末位 Q、再加 9998 分别恢复整段受损分差 18.02%、18.59%、23.39%。Q 增益区间跨零。原符参考花题 207 道中损 81，QKV 救 38 新损 0，联合 9998 救 41 新损 2。cliff bottlebrush 只扰末片红变粉，补 V 回红。整段受扰后联合补仍粉。[逐题表](tests/gpt5/result/p4485/risk/local/case_results.jsonl#L22)

**[换名强对照](tests/gpt5/result/p4485/cross/local/conclusion.json)。** P4478 卡片 2,112 问。40 科异参考花色 47 属、44 科同参考花色 85 属。保持名称跨问序预报物名值阻断效应 R=0.637、0.583。按接收方原幅度配平，补同名恢复 98.12%、96.78%。本种异名减同属错种异名，异色组多 10.29 点，同色组 24.60% 对 24.94%，净 −0.34 点 [−8.22,7.34]，仅 45/85 方向占优。两组科与色同时变化，不能归因于颜色。计入偏离目标方向的误差，同色组异名恢复 R=−1.391。原符参考花题 201 中损 6，本种异名救 3 新损 12。[输出投影](tests/gpt5/result/p4485/link/local/pairs.csv)对齐 48/85，拼写 55/85。无跨名地址证据。

**恢复入口。** .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4485_final.py。总清单 SHA-256 131708aa80ab9c01ebfdacb2fc48640b1ec4283c9f01ab43054003c41f638938。复用 tests/gpt5/result/p4485 的 forecast/local/locked.npz、read/local 的 block28/30、span/local 的词片名单及分支分数、cross/local 的 natural 和 scores、risk/local 逐题表、link/local/alignment.npz。停止同组扫层、末片同名单、同名遮挡及 9998 加剂量。下一步按科隔离，控制词片、名称长度、属、花色、问序，预测本种异名能否比错种异名多救且不伤近邻，同时计残余误差和拒识。在新科同属同色、异色组冻结验证。定位与保护都通过后再做同色双副本及重载。D 盘约 21.02 GiB，保留 20 GiB，运行器另查 1 GiB。

## 49. P4486 · 已指定干预的后果可预报，同色物种的异名仍难定位

**2026-12-19 08:19　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4889)、[七项清单](tests/gpt5/result/p4486/audit.json)、[复核](tests/gpt5/p4486_audit.py)。只读查重，按用户要求跳过中心登记、上传、归档。四轮 CUDA 串行。未写权重。第 17、18 条未变。P4478 已见 340 种、170 属、84 科。沿用同色 85、异色 47，另补与同色组共享 19 科的 38 个异色属的未测条件。19 科等权后两组旧异名净优势仅差 0.18 点，区间跨零。

**[正反向因果检验](tests/gpt5/result/p4486/effect/local/conclusion.json)。** 固定 B28/H6、B30/H5 物名读入的同属平均信号，翻转等长的个体差。用每题自然状态的局部导数预报 11 色分数正反半差，同色组 R=0.937，重叠科异色组 0.944，直连 0.148、0.151。用实测异名半差替代同名半差却为 −0.667、−0.495。已知配对预报两者同向与否 78/85，[独立排序再选配对](tests/gpt5/result/p4486/match/local/conclusion.json)只对 45/85，拼写 55/85。钳制 B34/9998 消去异名半差方向的 10.03%，在同名目标方向仅 −0.11 点。未找到单物种地址。

**[风险](tests/gpt5/result/p4486/risk/local/pairs.csv)和[计算背景](tests/gpt5/result/p4486/context/local/conclusion.json)。** 整段异名替换后 170/680 首选变化。导数预警 AUC=0.927，首二名差 0.835。完整词表预报放行 516 问仍漏 11 问。保持物种差输入，换另一部位的末段局部导数，R 降到 0.299。[只换 B31–33](tests/gpt5/result/p4486/pieces/local/pairs.csv)注意力 R=0.932，MLP 为 0.734，单换乘积两项系数 0.731，单换 MLP 输入归一化导数 0.938。窗口为事后探索。该差异衡量预测对当前计算背景的依赖，不能当成存储位置或注意力无关的证据。

**恢复入口。** 依次运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4486_final.py 和 p4486_audit.py。复用 pair/local/locked.npz，tangent/local 的 extra 和 pred，effect/local 的 scores 与 block34，risk、match 逐题表，context 和 pieces 的响应。先从物名与部位前缀预报后段两项系数，再做 B31–33 原生单元删除与恢复。控制强激活、错位、邻块、同色异名和拒识覆盖。新科、新问法验证前不升级持久写入。停止同组相似性扫层、重复双头遮挡和 9998 剂量。D 盘余约 21.005 GiB，保留 20 GiB，现有运行器另查 1 GiB，下一轮启动前核算峰值。

## 50. P4487 · 花与果的部位差可复用，同物的异名信号不能直接互换

**2026-12-19 08:40　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L4974) · [五项回执与索引](tests/gpt5/result/p4487/complete.json) · [本机复算](tests/gpt5/p4487_final.py)。按用户要求只读查重，跳过中心登记、上传和归档。三轮 CUDA 串行，无权重修改。AGENTS 第 17、18 条不变。47 个异色属开发，85 个同色属评估，40/44 科互斥。旧卡 1056 问复用前缀与原输出，补末位置原生输入，新问法评估 680 问。均为已见物种。花有参考，果仅对照行为。两种问法按旧、新顺序报告。

**[前缀](tests/gpt5/result/p4487/forecast/local/conclusion.json)与[因果检验](tests/gpt5/result/p4487/native/local/pairs.csv)。** B31–33 每块开发斜率前 64 的两项偏导，开发平均花果差预报 R=0.800、0.797，hs15 联合位置预报物种×部位双差 R=−0.116、0.007。删末位置所有乘积的交互，11 色分数双差沿原方向损失 42.45%、40.37%，归类改变 52、51/680。有参考的花原匹配 201、211/340，失去 4、2，新增 4、1。删斜率组损失 23.14%、22.30%，保留该组恢复 21.51、20.83 点，未胜乘积强度和邻块。仅去 B34/9998 的交互损失 8.59%、6.30%，B31–33 全删后钳回该单元只补 4.23、2.53 点。无独占存储证据。

**[交叉替换](tests/gpt5/result/p4487/transfer/local/pairs.csv)。** a=SiLU(g)，z=a·u。每名称四格内 s、p 是带符号物种与部位主效应。本块乘法新交叉项 m=sₐ·pᵤ+pₐ·sᵤ。保留其余项，以删 m 到自然输出双差的平方距离为分母，R恢复=1−替换误差平方和/该分母。保持实际物种项，换开发属部位均值 R恢复=0.744、0.728，仍有 28、22 问首选归类偏离自然输出。换另一名称的部位项 0.764、0.728。将另一名称的物种项与开发部位均值相乘为 −0.749、−0.517，配平也失败。hs15 物名差预报物种端仅 0.080、0.087。需要同属成对物种、花果两问的实测活值。不要把这个局部替换率当成单题召回或编辑率。例见[第 304、305 号](tests/gpt5/result/p4487/transfer/local/cases.csv)，两种苋参考均绿，俗名首选粉、绿，学名在旧卡均红、新问法均白，开发部位均值未救回 sandhill amaranth 的绿色。

**[等量风险](tests/gpt5/result/p4487/coverage/local/conclusion.json)。** P4486 整段异名扰动 680 问，局部首二名与全词表预报都放行 516，分别漏 40、11 次变化，全词表完整放行 16 属仍伤 1 属。放行 567 时漏 60、59.1（同分期望）。只作已见样本的拒识比较，不能以拒答代替双向编辑验收。

**恢复入口。** 设 PYTHONPATH 为 tests/gpt5;. 及 TMP、TEMP 为 D 盘 tests/gpt5_temp，执行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4487_final.py。总清单 SHA-256 39232d4a3c282b99aecd7574912464fdb73da1cd727d3365ac8343756c9b193a。先复用 field/local 的 x31–36、unit、prefix，forecast/local/locked.npz，native 与 transfer 的 scores，transfer/local/dev31–33，两套物种预报与均值，以及 P4478、P4486 原件。追 sᵤ 与 sₐ 的物名跨度来源及 down 写入，区分 QK 选择和 V/O 内容。先做单问可算的预测，另一名称、另一物种和另一部位实测量只用于评估。新科须平衡同色异色，区分两名均知、单名知和均错，冻结后比较词形、误配和同属近邻。停止原题扫层、删块和 9998 剂量。跨名定位与新科干预未过前不做持久写入。D 盘约余 20.54 GiB，保留 20 GiB。五目录合计约 474 MiB，续跑前重核峰值。

## 51. P4488 · 单问与双差要一起验收，物名内容有因果作用

**2026-12-19 09:01　GPT5，Qwen3-14B。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5066) · [回执和产物清单](tests/gpt5/result/p4488/audit.json) · [复算](tests/gpt5/p4488_verify.py)。按用户要求只读查重，跳过中心登记、上传和归档。AGENTS 第 17、18 条不变。沿用 P4487，47 个异色属开发，85 个同色属评估，旧卡与改写各 680 问，均已见。3 次 CUDA 串行含纠错，不改权重。以下均依次列旧卡和改写。

**[单题](tests/gpt5/result/p4488/record/local/pairs.csv)与[误差](tests/gpt5/result/p4488/reference/local/conclusion.json)。** 用当前题的两个乘数减去开发部位均值，乘另一侧的平均花果半差，再相加。在 B31–33 末位删这项，对 P4487 四格删新交叉项的效果，颜色双差 R=0.634、0.642，逐题 R=−9.767、−7.186。单题误差中部位主效应占 81.69%、80.08%，同属相减会消去。即便事后允许最优统一缩放，逐题 R 仅 0.053、0.057。四格量依赖参照物，不能视为单物固有坐标。

**[干预](tests/gpt5/result/p4488/factor/local/conclusion.json)。** 只将 B28/H6 和 B30/H5 末位读入的物名 V 内容换成开发均值，B31–33 新交叉项写入与颜色双差分别损失 20.26%、16.51% 和 15.71%、14.12%。只换物名总注意力与内部权重，颜色损失 4.46%、5.39%。V 效应胜相邻头和等幅错位。二类替换强度不同，不能泛化为注意力不重要。全换后恢复新交叉项补 4.29、3.96 点，未过 5 点门。恢复全部乘积交互补 7.28、6.08 点，仍用四格活值。恢复 B34/9998 仅补 0.92、0.36 点，均跨零。sandhill amaranth 的俗名花色在只换 V 后旧问法仍绿，改写变黄，seaside amaranth 仍粉。

**[预报](tests/gpt5/result/p4488/aligned/local/conclusion.json)和[单题固定参照](tests/gpt5/result/p4488/anchor/local/conclusion.json)。** hs15 整名均值配对 63、64/85，未稳定胜拼写 53/85。改以自然减只换 V 的色差为目标，44 科逐科留出，双头物名读入预报单问 R=0.507、0.452，双差仅 −0.011、0.065。用因果响应推断学名和俗名配对 48、47/85。170 个评估物种中 62 种的两名称×两问法花色都对，双方均对的 21 对各配对正确 14 对，异名迁移相对误配优势区间跨零。果色无真值。未验证单条精确编辑。

**恢复入口。** 依次取 record、aligned、reference、factor、anchor 下的 local。single 开跑前停用，仅由 record 调用采集函数。predict 平均物名索引错位，85/85 作废，使用 aligned。read 乘积投影分母为零，使用 factor。修正前后其他 28 臂前 15 项全等。设 PYTHONPATH 为 tests/gpt5;. 及 TMP、TEMP 为 D 盘 tests/gpt5_temp，执行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4488_verify.py。清单 SHA-256 1e7e6d2172f8f046ff73c8dc4e26bd678548d0fa974b3e35b89c8d4dfa4acea5。D 盘余约 20.39 GiB，保留 20 GiB，先重核峰值。复用 record 的 head28、head30、mean15、mean31–33、write31–33，aligned/pred、factor/b28–34 与 scores、anchor/oof 和 P4478/P4487 原件。先追物名各词片到 V 行与 O 列的来源，单问固定参照和同属个体差并列验收。新科须多近邻、有花及其他部位参考，按双名称已知情况分层。停止原样扫层、调倍率、双头替换和 9998 剂量，定位未过不升级持久改写。

## 52. P4489 · 物名 MLP 来源可重现双头效应，跨名称定位仍未过门

**2026-12-19 09:25　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5153) · [七次只读查重与运行清单](tests/gpt5/result/p4489/audit.json) · [复算](tests/gpt5/p4489_verify.py)。AGENTS 第 17、18 条不变，按用户指令跳过中心登记、上传与归档。复用 P4488 的 Qwen3-14B BF16 已见材料。开发 47 属，评估 44 科 85 个同参考花色属，170 种，两问法各 680 题。仅花色有资料参考。两名称×两问法花色全对 62 种，属内双方全对 21 对。没有改权重或新增盲测。

**[从词片到双头](tests/gpt5/result/p4489/span/local/conclusion.json)和[干预](tests/gpt5/result/p4489/effect/local/conclusion.json)。** 868 个前缀、4,926 个物名词片，B28/H6 和 B30/H5 物名 V 与旧值逐位相同。以自然 RMS 增益分解嵌入、注意力和 MLP 残差写入，重建误差 0.271%、0.265%。两头在末位只扣物名 MLP 来源相对开发参照的部分，重现 P4488 整个物名 V 替换效果的单题 R=0.907、0.895，同属花果双差 R=0.799、0.812。该量衡量一次干预的拟合，不代表知识占比。sandhill amaranth 俗名问花从绿、绿变为绿、黄，与完整替换一致，seaside amaranth 仍粉、粉，后者原先已错。

**[原生行列](tests/gpt5/result/p4489/rank/local/cases.csv)与[同属定位](tests/gpt5/result/p4489/identity/local/conclusion.json)。** V 行首选 215→O855、153→O665，输入坐标 4044、3270，标量 B28.V[197,2298]、B30.V[153,1714]。每头分别取前 16 行、128 坐标、128 标量都未稳胜同预算对照。每头只扣排首位标量的读入贡献，23、14 次首词归类变化全在原分差 ≤0.25 处，明确转色 0、0。MLP 来源均值配对学名和俗名 64、63/85，未稳胜拼写 53/85。用扣除后的花果颜色响应配对仅 47、50/85。即使限于稳定 21 对也只有 10、12 对。不能认作单物地址。

**[实际改上游](tests/gpt5/result/p4489/upstream/local/conclusion.json)与[等相对量](tests/gpt5/result/p4489/balanced/local/conclusion.json)。** 物名各词片减半干净 MLP 写入与开发均值的差，逐层重算，仅让两个头的物名 V 变化传入答案。B5–12 比循环错位的净投影单题 0.546、0.544，双差 0.442、0.494，B20–27 未过。直接累加再算 RMS 不能同时预报单题与双差。每词片按写入前残差范数 2% 作正反扰动，早段减后段净投影单题 0.00312、0.00273，双差 −0.00076、0.01708，均低于 0.02。两轮幅度、归一及正反口径不同。不能断言早段普遍占优、无贡献或存在唯一存储层。

**恢复及下一步。** 复用 span/local 的 slots 与 b28、b30，rank/local/locked.npy，effect、upstream、symmetric 下的 scores、剂量与各自分支，identity 的配对表。symmetric 采集完成后计分局部变量冲突，保留 failed 索引，读 symmetric 原始数据与 balanced 修复计分，勿重跑。沿用第 51 节环境，执行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4489_verify.py。112,880 个条件归类和连续指标同机复算，审计 SHA-256 eccbf62e2a61c76bd05241218faa9caf5502357a85d8af8a4ea3030f415fc170。D 盘余约 20.15 GiB，保留 20 GiB，先核新增峰值。先查整名各词片去拼写和同属共有量后的异名匹配，以及正反、错位、直接与实际读入间的差异。按预测的最易误配邻居追门控单元，单问与双差并验。新科须多近邻、花与其他部位参考齐备。停止原样扫层、调剂量、重复双头和 9998。定位与误伤预报未过前不做持久改写。

## 53. P4490 · 同属配对高估单物定位，小扰动要复核计算精度

**2026-12-19 09:44　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5262) · [五阶段清单](tests/gpt5/result/p4490/complete.json) · [主复算](tests/gpt5/p4490_verify.py) · [竞争者复核](tests/gpt5/p4490_final.py)。按要求仅中心只读查重，未登记、上传或归档。AGENTS 第 17、18 条不变。Qwen3-14B 沿 P4489 的 47 开发属和 85 个同参考花色评估属，44 评估科、170 种、两问法各 680 题，均已见。果色无真值，21 对双方花色均稳定答对。未做权重编辑。

**[独立定位](tests/gpt5/result/p4490/rivals/local/pairs.csv)。** 两种问法同时通过时，原始物名 V 在属内两两联合分配正确 62/85 属。只保留同属候选，要求每种学名与俗名独立互为第一，完整属只剩 8/85。全 170 个候选中为 4/85，21 个双方稳定答对花色的属中 0/21。单物互选成功 34/170，20 种只输同属，36 种只输属外，80 种内外均输。提供正确属仅能救回 36/136。B5–12 全乘积均值的相应完整属数为 64、12、3。两种苋联合配对正确，sandhill amaranth 能独立找回，seaside amaranth 两种问法均输同属。

**[词片](tests/gpt5/result/p4490/alias/local/pairs.csv)与[单元](tests/gpt5/result/p4490/units/local/pairs.csv)。** 七项词片关系去开发集可预测的词形后，每种问法互选 20、17/170，原始 V 为 36、38。按开发属学名与俗名差的乘积和实际下投影到 V 的强度，在 B5–12 与 B20–27 每块选 16 单元，同属分配 65、62/85，强度对照 68、68。隔科单题换 V 颜色响应 R 为 0.130、−0.022，双差 −0.537、−0.503。原生乘积写入的两个窗口到两头复算误差 0.379%–0.614%。单元排序仅作候选。

**[传播](tests/gpt5/result/p4490/relay/local/pairs.csv)与[精度](tests/gpt5/result/p4490/precision/local/pairs.csv)。** 2% 正反微扰的直接累加与真实逐层重算，在 V 处单题奇部余弦早段 0.178、0.197，后段 0.638、0.656。固定前缀与目标头已施加值，逐位核对 BF16 重放。两头分别扰动的奇部相加预测联合变化，原生八格 R 均负，只升末评分仍未过门，B28 起答案位置用 FP32 八格 R 均超过 0.99997。显式注意力与原生 SDPA 也有实现差异。不能拿原生小信号的相加失败断言强耦合，不能据此推广为一般线性。早段相对后段的净投影仍未过 0.02。

**恢复。** [逐物表](tests/gpt5/result/p4490/rivals/local/cases.csv) 以 method=V、token=0、hit=1 取 30 种无共同物名词片的稳定候选，local=0、outside=1 取仅输同属者。竞争者需按对应方法的相似矩阵重取，alias 的逐物名单只属于 pieces_clean。复用 alias/scores、units 的 b5–12 和 b20–27、kernels、results、precision 的 precision 与 trace，均在各自 local 目录。以第 51 节环境顺序运行 p4490_verify.py 与 p4490_final.py。完整清单 SHA-256 e48df2cc563e76d54d208adfbb97a48ad18a162f7e607f57bd812adcc4a45b2f。D 盘约 20.08 GiB，先重核 20 GiB 以上的新增余量。先用已存带符号列、门控和部位出现后的查询，预报每个物种最强竞争者与花果颜色响应，再在同一注意力实现内作精度对照。停做原样调剂量和扩宽名单，不用联合配对代替单条定位。过门前不做持久改写。

## 54. P4491 同一物名的花果读入可以互换到什么程度

**2026-12-19 11:29　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5376) · [五阶段清单](tests/gpt5/result/p4491/complete.json) · [初审](tests/gpt5/p4491_verify.py) · [校正复算](tests/gpt5/p4491_final.py)。按要求只做中心只读查重，无登记、上传或归档。AGENTS 第 17、18 条未变。仍为 P4490 已见的 Qwen3-14B、44 评估科 85 属 170 种，两问法各 680 题。仅 21 对两名两问法均答对花色，果无真值。无权重修改。

**[花果交叉](tests/gpt5/result/p4491/factor/local/conclusion.json)。** 在末位 B28/H6、B30/H5，扣除 D = 物名总注意力 × 物名内加权的 V 与开发均值之差。保持接收题及物名相同，只把这两个头计算 D 的总量与内部权重换成问另一部位时的值。预测本题换 V 的 11 色响应，原生单题 R 为 0.977、0.959，同属物种×部位双差 0.731、0.689，末段 FP32 双差 0.819、0.779。八条件 Shapley 分解，原生双差沿目标的接收题投影 0.980、0.977。接收题含其他头、残差、非物名位置和其余计算。不能把投影当存储占比，或据此定位到下游某层。改写问 sandhill amaranth 的花，换 V 从绿到黄，改用果题权重仍黄，换成同属错误学名的等幅方向也黄。seaside 原答粉，未满足编辑基线。

**[异名勘误](tests/gpt5/result/p4491/matched/local/pairs.csv)。** transfer 预报取异或 1 和 3，评分误取 1 和 2，原预报作废。factor 的 neighborN 是同类名称的别种，仅作混杂对照。正确两位供体为 aliasN 和 otherN。按物种、属、问法、名称类型、部位重新核对 1,360 道和两头干预向量。正确异名更接近原生颜色效应仅 349、346/680。用两头 O 投影后距离预测哪一方更接近，原生 62.65%、64.41%，四格三格过，旧卡原生对 V 增益 3.97 点低于 5 点，区间跨零。已见校正，仅用 [matched 逐题表](tests/gpt5/result/p4491/matched/local/cases.csv)。

**[单元](tests/gpt5/result/p4491/joint/local/pairs.csv)与[舍入](tests/gpt5/result/p4491/round/local/pairs.csv)。** 256 单元带符号直接写入加真实权重，互认 6/170，颜色双差预测 R 为 −0.141、−0.136，未胜强度对照。完整 V 差用实际权重比开发平均权重提高单题预测，却使互认从 33 降至 13 种。在同一显式注意力实现里只改末位残差舍入，2% 正反微扰的两头相加预测双差 R 从均大于 0.99997 降到 −0.292 至 −0.061。全门 6/8，早段单题未过。大信号双差仍为 0.982、0.985。不能由原生小信号不相加断言强交互。

**恢复与下一步。** 按第 51 节环境依次运行 p4491_verify.py、p4491_final.py。清单 SHA-256 bf36c0782dc9d19124bce421f4b0e7c6b1d2e311fc991dcf49e9ffa62629eed5。D 盘余约 108.9 GiB，启动前重查。复用 joint/local/pred.npz、factor/local 下 d28、d30、dose、unit、scores，matched/local 下 donors、cases，以及 P4487 field、P4488 record。先用同一题可见信息预测接收侧的调制，分开非物名位置、目标头外残差、B31–33 门控，控制名称形式、等幅错位与同色竞争者。先按科隔离预测单题和双差，再固定 D 对候选作删除和恢复。停做加宽名单、9998 扫剂量和重复双头遮挡。过独立定位和误伤门再做同色双向重载。

## 55. P4492 固定物名改变量后的三块作用和 B34/9998

**2026-12-19 11:47　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5490) · [审计](tests/gpt5/result/p4492/audit.json) · [复算](tests/gpt5/p4492_verify.py)。按要求只读查重，无登记、上传或归档。AGENTS 第 17、18 条未变。P4491 的 Qwen3-14B 已见 44 科 85 属 170 种，旧卡和改写各 680 问。以开发平均权重扣除同名花果相同的物名分量 devNoPart，仅在末位 B28/H6、B30/H5。BF16 实际花果施加量相对差 0.244%，末段 FP32 另用直接减同一 D 复核。果色无真值。没有持久编辑。

**[路径](tests/gpt5/result/p4492/path/local/pairs.csv)。** 颜色效应为自身固定与扣除后 11 色中心分数的差。把 B31–33 末位乘积钳回各自自然值，同属两种花果效应双差沿原方向减弱 65.48%、63.58%，末段 FP32 为 67.59%、65.92%。四组通路平均分配联合项，三块合计约 36%、37%。两项不能当作存储比例。每块 64 个斜率单元删去或保留都有效，但未比强激活组多 5 点。改写问 sandhill amaranth 的花，原答绿，扣 D 后未归类，固定三块恢复绿，单独钳回 9998 仍未归类。

**[9998](tests/gpt5/result/p4492/hue/local/pairs.csv) 与 [联合干预](tests/gpt5/result/p4492/link/local/pairs.csv)。** 单独固定 9998 原生双差衰减 14.12%、13.62%，超过等幅 9999 对照 6.04、8.43 点。固定三块，再单独回填三块可响应时的 9998，沿原方向恢复 4.82、3.92 点，超过等幅 15391 对照 3.59、5.88 点。单独白色对比恢复 24.37、30.58 点，其余十色 2.08、−0.33 点，分母不同。两种精度下去白色均未过恢复门。白色双差能量占比对精度敏感。white 初次 CPU 复算对 44 维拼接的处理不当，恒等式检查中止，修正后只读 hue。

**[预测](tests/gpt5/result/p4492/predict/local/pairs.csv) 与 [更强对照](tests/gpt5/result/p4492/stress/local/pairs.csv)。** 隔科旧卡拟合，物名与斜率交乘核原生双差 R 为 0.176、0.206，加法 0.123、0.139，分别自乘 0.183、0.196。异名干预误差排序 63.97%、66.62%，未稳定胜加法和 O 投影。未确认特定斜率算法。仅去物名之外的注意力项响应，原生双差衰减 24.35%、23.73%，末段 FP32 为 17.37%、16.00%。仅去部位词项原生 10.35%、6.87%，末段 FP32 近零。位置数和强度未配平。

**恢复与下一步。** 沿用第 51 节环境，运行 .venv/Scripts/python.exe -u tests/gpt5/p4492_verify.py。审计 SHA-256 54358ade03d034ac54ef5ed0bf566592bc6202aaf6e8b234a1a30b8332344802。D 盘约 108.88 GiB，先重查。复用 predict/local/pred、stress/local 的 fixed 和 donor、path 与 link 各自 local 的 scores、applied28/30、unit、amp，以及 P4487 field 的 x34 和逐单元数据。B34 整块钳制原生双差衰减 48.21%、47.49%。先逐题预报整块与单元干预之差，再用联合干预分辨其余路径，避免直接相减当作独立贡献。拆开末位自注意力、部位后公共词和其他前缀，匹配位置数和强度。停做 9998 扫量、旧题扩大斜率名单和仅基于调分的编辑。独立定位、跨名和近邻误伤均过门才进入双向重载。

## 56. P4493　哪种信号更像原题、哪些单元参与传递

**2026-12-19 12:08　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5605) · [审计](tests/gpt5/result/p4493/audit.json) · [复算](tests/gpt5/p4493_verify.py)。只读查重，无中心登记、上传或归档。AGENTS 第 17、18 条未变。复用 Qwen3-14B 已见 44 科 85 属 170 种，旧卡和改写各 680 题。原有两问法、两名花色均对 62/170 种、21/85 对，果无真值。以下衡量模型响应。未获新盲测、容量或持久编辑证据。

**[预测](tests/gpt5/result/p4493/trace/local/pairs.csv)。** 继承第 55 节固定 D，主指标为去白重中心后同属两种花果差的双差。逐题取 B34 全部乘积钳回自然值与仅钳 9998 两条件的向量差 x。使用真实权重和自然状态从 B28 至 B39 传播导数，B34 处只传 9998 以外的乘积变化。原生双差 R 为 0.554、0.571，末段 FP32 为 0.935、0.935，原生直接接最终读出 0.340、0.387，[交乘核](tests/gpt5/result/p4493/predict/local/pairs.csv) 0.089、0.115。已使用多层实测状态。不可当作从嵌入直接取得颜色。

**[位置与单元群](tests/gpt5/result/p4493/trial/local/pairs.csv)。** 只允许物名来源变化与全部响应之差作参照。逐层取消末位自注意力自身项的变化，原生双差投影 62.25%、62.62%，比 O 前匹配同强度的前一位置多 20.10、17.36 点。末段 FP32 多 69.82、72.10 点。涉及末位的值和权重，不能把分项相加。B34 颜色排名前 64 单元沿 x 恢复 59.49%、68.12%，未比按幅度选的对照多 5 点。两种投影分母不同。

**[六个单元](tests/gpt5/result/p4493/cells/local/pairs.csv)。** 固定 9998 后，主检验 8362 单独响应的原生双差恢复 25.00%、25.63%，比等幅错位多 7.30、10.46 点，反向钳制衰减 28.02%、25.81%。最大单色对比蓝在原生只占约 20%，末段 FP32 约 77%–80%。7339、15391 描述性通过，后者不能当普遍无效对照。其余三者未全过。改写问 sandhill amaranth 的花，扣 D 后固定 B34 全部恢复绿，只放开 8362 又无法归类，旧卡均绿。

**[异名与误配](tests/gpt5/result/p4493/cells/local/conclusion.json)。** 改用 P4491 实际物名信号，两个头分别等幅。以本名干预为参照，预测同种异名及同属另一种异名哪个更接近，按 11 色分数平方距离。自然导数原生命中 83.24%、84.85%，P4492 交乘核 63.97%、66.62%。总选本种仅 51.32%、50.88%。改写题预测并实测近邻更像 sandhill amaranth 本名，旧卡原生预测错。预报混淆与识别物种必须分开。

**恢复及停做条件。** 沿用第 51 节环境，运行 .venv/Scripts/python.exe -u tests/gpt5/p4493_verify.py，保留各阶段原线程设置。审计 SHA-256 df2c2a038e35a7c7f1c15874c31c8dd6bbb785a24677e48563d776758c99a8d9。D 盘约 108.8 GiB，先重查。优先复用 cells/local/gradient.npy（固定 D、本名、同种异名、同属误配、六单元）、trace/local 的 locked.npz、dz.npy、ranking.npz 及 trial、cells 的 scores.npz。先检验去白、换问法、间隔与拒识，再以共享或换接收态的导数和等 O 后剂量对照。三方向不足以复原完整映射。追到部位出现前后，另备新科花果双真值、多邻居双名材料。停做旧题扩名单、9998 扫量及调分编辑。独立定位、跨名与最坏近邻保护均过门后再做同色双向改写与重载。

## 57. P4494　预测颜色干扰与认回物种需要分别检验

**2026-12-19 12:26　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5704) · [审计](tests/gpt5/result/p4494/audit.json) · [复算](tests/gpt5/p4494_verify.py)。只读查重，跳过登记、上传和中心归档。AGENTS 第 17、18 条不变。Qwen3-14B，沿用第 56 节 44 科 85 属 170 种，双名、花果、两问法各 680 题，均已见，果色无真值。以下主要观察扣物名信号后各色分数的相对变化，删除白色输出后对十色重中心。没有百万容量、重载写入或新盲测结论。

**[排序](tests/gpt5/result/p4494/contrast/local/pairs.csv)与[接收态](tests/gpt5/result/p4494/orientation/local/pairs.csv)。** B28/H6、B30/H5 末位各 128 维，固定邻头。保存 1,736 条自然状态的 11×256 局部导数 J。对齐头输入幅度时，同种和同属异名谁更像本名，原生两问法命中 81.62%、83.68%。预报间隔 ≥0.30 的 122、129 题全中，未过 25% 覆盖门。输入不变时换同名另一部位接收态，命中 68.53%、64.41%，换同属同词形另一种为 77.35%、80.15%，后者差距不足 5 点。向量变化应取 −JΔd，本题 R 0.940、0.947。reverse 最初 R 正负号相反作废，改读 orientation，排序逐项相同。

**[170 种互查](tests/gpt5/result/p4494/pool/local/pairs.csv)与[原模型干预](tests/gpt5/result/p4494/contest/local/pairs.csv)。** 各头 O 后等幅，按本题 J 的十色距离在 170 个名字中选首位。旧卡和改写分别认对 63、71/680 题。要求两名双向、两部位两问法全中，J 首选 0/170 种，物名 V 首选 34/170，O 距离 12/170，接收矩阵余弦 4/170。实际干预冻结首选，相对本名的十色向量平方误差，本题 J 比按部位平均 J 低 39.12%、40.18%，比 V 低 69.20%、67.67%。没有实测全部候选。改写问 sandhill amaranth 花色，J 选了近邻，距本名 0.230，真学名 0.270。钳制末位自注意力自身变化或 B34 乘积，预报候选减本名向量的改变量，原生 R 分别 0.481、0.447 和 0.778、0.783。

**[上游复核](tests/gpt5/result/p4494/route/local/pairs.csv)。** 复用 P4489 upstream、symmetric 和 P4490 precision。物名处 B5–12 较大单向 MLP 干预，给定两头实际传入量后，本题 J 预报同属花果双差原生 R 0.764、0.842，直接累加再归一化 0.078、0.095。B20–27 实际量为 0.245、0.221。2% 正反微扰两段原生双差均未过，末段 FP32 均超过 0.999，不能外推为全链条预测。

**恢复与下一步。** 沿用第 51 节环境运行 .venv/Scripts/python.exe -u tests/gpt5/p4494_verify.py。审计 SHA-256 6bfeff036d02246de982a73d7b2f5ccd267b2acf31b425d48250f3ce67fdd5b7。D 盘约 108.65 GiB，先重核。margin 因中心化误差失败，用 contrast。matrix 因显存保护失败，用 reverse 的 full、noS、no34、project，保留逐批复用显存。复用 pool 的 choices、scores，contest 的 H28、H30、vectors、applied、scores 及 route 的 pred。先在部位出现之前预测物名写入经后层重算到两头 V 的 256 维变化，区分 QK、V/O、门控和归一化，再接 J。用直加和错位对照，不用下游实测量充当上游预测。身份与误伤分开验收，下一批新科须多近邻和花果双真值。停做按颜色独立选目标、旧题拒识调阈值和扫描 9998。身份、跨名和最坏近邻保护过门后再做双向同色重载。

## 58. P4495　浅层物名扰动能预报到哪里

**2026-12-19 12:51　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5819) · [审计](tests/gpt5/result/p4495/audit.json) · [复算](tests/gpt5/p4495_verify.py)。只读查重，跳过登记、上传和中心归档。AGENTS 第 17、18 条不变。Qwen3-14B，复用第 56–57 节 44 科 85 属 170 种，旧卡与改写各 680 题，含双名与花果，全部已见。仅 21 对花色基线全对，果无真值。下列 R 为干预变化的零预测相对平方误差改善，物种×部位双差，颜色去白后十色重中心。

**[逐层预报](tests/gpt5/result/p4495/stream/local/pairs.csv)及[同方向剂量](tests/gpt5/result/p4495/dose/local/pairs.csv)。** 原生自然状态上沿 QK、V、门、上投影与 RMS 导数，从物名写入预报 B28/H6 和 B30/H5 的物名 V 加权变化，接 P4494 固定 J。B5–12 每层减去相对开发均值偏差的一半为满档。1/4 档传入 R .875、.883，直加 .014、.023，原生十色 .172、.137，只提高末评分精度 .438、.434，从 B28 提高答案位置精度 .889、.889。满档传入 .112、.144，较直加未过主门，末段 FP32 仍仅 .118、.118，给定实际两头变化后 .863、.927。微小扰动要核查算术实现，大扰动要解决上游非线性。改写问 sandhill amaranth，满档花绿转紫、果白转棕，同物保护不成立，且此操作施于所有名字。B20–27 大单向传入 .881、.882，不能据此认定固定层界。

**[原模型固定分支](tests/gpt5/result/p4495/paths/local/pairs.csv)及[四格分析](tests/gpt5/result/p4495/factor/local/pairs.csv)。** B5–12 满档，保持同一写入。与完整变化比较，B6–29 物名投影全部固定、只开放注意力、只开放 MLP 的原生十色双差 R 依次 .085/.110、.088/.119、.359/.400。只开放 B6–19 为 .605/.625，只开放 B20–29 为 .035/.086。注意力和 MLP 两路单开之和扣去全固定，预报全开时的传入相对平方误差 .554/.534，十色 .731/.693。给定实测传入交互再接 J，十色交互 R .640/.633。分支联合作用已在读入时可见。单个模块固定后的效果，一阶预报未全面通过。剂量来源选择了 MLP，不能外推为自然存储位置。

**复用和下一步。** 延用第 51 节环境，运行 .venv/Scripts/python.exe -u tests/gpt5/p4495_verify.py。四阶段报告同机复算通过，另核 764 项。审计 SHA-256 34953d9af8488dc9f4e072dd27eaa5ea591086258b59bc9c63ac9232f2c2e17f。D 盘约 108.59 GiB，开工先核。trace 显存保护，用 stream。clamp 命名冲突，用 paths。复用 stream 的 trace、energy 和 paths 的 d28、d30、scores、precision、doses、energy。paths 头值按 BR 编号，分数加 2，四档正反顺序为 [13,14,15,16,17,18,0,19]。先定位物名能量轨迹在哪段开始偏离，再比较仅重算 RMS、门与上投影乘积、QK 与 V、联合重算的有限步预报。禁用干预后实测头值充当独立输入。保留原生、末评分 FP32 和末段 FP32 三种口径。停止原题扫 9998 和仅调末位分数。另备新科、多近邻、双名称和花果双真值，定位与误伤过门后才做同色双向改写和重载。

## 59. P4496　门乘积的二阶修正与同色近邻预警

**2026-12-19 13:18　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L5919) · [审计](tests/gpt5/result/p4496/audit.json) · [复算](tests/gpt5/p4496_verify.py)。只读查重，无登记、上传或中心归档。AGENTS 第 17、18 条未变。沿第 58 节 Qwen3-14B 已见 44 科 85 属 170 种，旧卡、改写各 680 题。以下 R 为满档减法的物种×部位双差相对零预报的平方误差改善，顺序旧卡、改写。自然前缀重建预测，P4495 干预实测量只作真值或标明的诊断。

**[幅度](tests/gpt5/result/p4496/energy/local/pairs.csv)与[分组计算](tests/gpt5/result/p4496/finite2/local/pairs.csv)。** 满档减法幅度误差下界在 B11 起连续三块过同时带，反向 B13。即使每题每头独立事后缩放，减法单题传入 R 至多 .183/.181。只按一阶推算的传入双差 R .112/.144。残差 RMS 与门乘积改为有限增量、注意力保留一阶，传入 .704/.692，原生十色 .557/.675。仅在 B6–20 修正全部三项，原生 .614/.645。全开前缀重算只是计算参照。finite 因非有限值失败，读 finite2 的 source.json，满档仅修正乘积的 M 从 B20 失稳，最终 64 题传入非有限，整组排除，其他 29 组保留。

**[单元](tests/gpt5/result/p4496/product/local/units.csv)和[计算分支](tests/gpt5/result/p4496/product/local/pairs.csv)。** 保留残差 RMS 和注意力有限增量。MLP 门 S=SiLU，上投影 u。每层、每词片按 |S′(g)δgδu+½S″(g)u(δg)²| 排序，精算乘积变化 1,024/17,408 个，其余仍算一阶。传入双差 R .820/.807，原生十色 .635/.730。1,024、4,096 胜同预算线性和固定随机，128 失败。全量计算了投影和选择量，不是压缩率或知识份额。B11 的 7112 入选频率约 51.5%/53.4%，尚无单元因果判决。直接用二阶式预报原模型固定分支的四格交互，门×上投影十色 R .442/.436，权重×V 仅 .084/−.028，后者未过。

**[首位](tests/gpt5/result/p4496/switch/local/pairs.csv)和[风险](tests/gpt5/result/p4496/risk/local/pairs.csv)。** 保留白色，十一色候选。动态 1,024 对首位改变命中 105/123、80/96，预警 124、97 次。能预报改写 sandhill amaranth 花绿转紫、果白转棕。两花都答对的 87/97 个名称形式配对中，实测只有 4/6 组仅一花改变，其余三问保持，未过 20 阳性门。21 对双名与两问法基线都正确的近邻，稳定仅一物花变到同新色为 0/21。扰动作用所有名字，未指定目标、未编辑参数，果无真值。

**复用及下一步。** 第 51 节环境运行 .venv/Scripts/python.exe -u tests/gpt5/p4496_verify.py，五阶段报告及失败链同机核验，另核 1,357 项。审计 SHA-256 586a57dac8807a6e981b2b79ce7d05ab76bd38a1b8c96fd08dbf533950fe3414。D 盘约 108.50 GiB，先重核。复用 finite2、product 的 estimate、energy、source，product 的 count、units，switch 和 risk 的逐题表。固定名单与动态选择分开，先在新科双名、多同色邻居和花果双真值上验证混合项、二阶与 1,024，再用匹配对照做原模型单元固定与救援，沿投影行列追到标量。另核 QK 与 V 的四格误差是否来自数值精度和截断。停做旧题重调 K、剂量、首位阈值及单扫 9998。身份与最坏近邻保护过门后才做两副本同色双向同新色改写及重载。

## 60. 物名 B11 可改变颜色信号，跨名称身份检验失败

**2026-12-19 13:41　GPT5。** [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L6046) · [本地审计](tests/gpt5/result/p4497/audit.json) · [核验](tests/gpt5/p4497_verify.py)。按用户要求只读查重，无中心登记、上传或归档。AGENTS 第 17、18 条不变。第 58–59 节 Qwen3-14B 同一已见 85 属、170 种、双名、花果、旧卡和改写共 1,360 题。新干预。R 为相对预报无变化的平方误差改善，以下双数为旧卡、改写。

**[材料](tests/gpt5/result/p4497/pool/local/pairs.csv)与[误差](tests/gpt5/result/p4497/precision/local/pairs.csv)。** P4476 现有候选剔除既用物种和异名后，有花色 3,554 种，花果都有 58 种，两部位各有两个字段且异色 0 种。连此前实测科也排除只余 52 种，花果都有 0 种。此库不能满足新科多近邻双真值。P4495 的注意力权重×内容四格，经物种×部位双差，二阶预报十色原生 R .084、−.027，末段 FP32 .148、−.011。按自然轨迹[完整计算门变化](tests/gpt5/result/p4497/dense/local/pairs.csv)后，传入 .993、.985，原生 .434、.489，末段 FP32 .797、.846。后处理精度不能单独解决失准。完整计算只作定位参照。

**[实际固定与补回](tests/gpt5/result/p4497/native/local/pairs.csv)。** 物名位置同一外源减法，B11 把相应门乘积设回自然值。整层作用为受扰减去整层固定。二阶项绝对值最高的 1,024 个单元，固定它们对整层十色双差的恢复 R .400、.408，匹配组 −.064、.012。整层固定再只补回二阶组 .417、.393，补回匹配组 −.029、−.013。事前独立预报固定二阶组的真实改变量 R .528、.581。**同数目按一阶选，固定恢复更好**，.507、.520，作用剂量也更大。7112 单独固定 .017、−.024，双差能量对匹配单元的优势区间过零。未验证一阶补回。

**[跨名识别](tests/gpt5/result/p4497/identity/local/pairs.csv)。** 仅借名单，值取本题。名单重合在同名换问法对同属另一名时 94.71%、94.71%，仅用词片达 100%。真异名对同属假异名 50.74%、47.94%。按实际干预的十色恢复选真异名 51.47%、48.24%，双目标双名双问法全胜 0/85，花基线全对子集 0/21。两类名称分别等长仅 4 对。跨名未过，不能认定找到了物种地址。例见 [sandhill amaranth](tests/gpt5/result/p4497/native/local/cases.csv) 改写，完整扰动花紫果棕，固定二阶组黄白，只补回二阶组紫棕。涉及两部位，没有定向或持久改色。

**[失败与重算](tests/gpt5/result/p4497/transfer/local/pairs.csv)。** forecast 控制的逐层 1,024 预报误差 1.37%，保留失败。只按 dense 读 forecast 的 units 与 estimate 前 15 组。恢复 P4496 运算、27 组排列，transfer 的六个未固定控制误差和逐层入选计数差均为零。但逐层 1,024 对注意力四格十色双差 R −.367、−.196，不能从总量预报推到交互。原生单层固定与跨层近似分开。native 的 d28、d30 按 TEST，scores、precision 多两列，另有 clamp 逐词片与 identity 逐名表。第 51 节环境运行 .venv/Scripts/python.exe -u tests/gpt5/p4497_verify.py，六阶段同机复算、失败链和另 843 项核验。清单 SHA-256 527e014365d533bba755b084234f642ad62f294928fe477511288099ae6c7519。D 盘约 108.38 GiB，开工先复核。

**继续。** 优先查自然同物异名的整段有符号门乘积与下投影列，分开词形、属和部位，逐步验到两头 V，检验同色近邻中能否越过词片基线。以相同下投影剂量比较一阶、二阶，补一阶的互补救援。另补新科双名、多邻居及花果双参考。停做原题调 K、单扫 7112 或 9998。跨名与最坏近邻保护过门后才上两副本同色双向同新色重载。

## 61. 同色近邻的 B11 等幅干预、逐词片读取与花果分离

**2026-12-19 14:05　GPT5。** [P4498](research/gpt5/docs/AGI_GPT5_MEMO.md#L6130) · [总清单](tests/gpt5/result/p4498/complete.json) · [核心复算](tests/gpt5/p4498_verify.py) · [补充核验](tests/gpt5/p4498_complete.py)。按用户要求各阶段只读查重，无登记、上传或中心归档。AGENTS 第 17、18 条不变。承接第 60 节，原 Qwen3-14B 和已见 44 科 85 属 170 种同属同参考花色材料，1,360 题，21 对花基线全对，果色无独立真值。新干预和同机复算，无新盲测。R 为相对零差预测的平方误差改善，双数按旧卡、改写排列。双差为两物种各自花减果再相减。十色去白再中心化，候选第一另含白。

**[等幅移除和补回](tests/gpt5/result/p4498/dose/local/pairs.csv)。** 沿用 P4497 名单和 B5–12 名称位置外源减法。B11 按一阶 L 或二阶 T 幅值各选 1,024 个单元。逐词片在下投影后把移除和补回四个步长缩为最短者，实际改变量均在 ±5% 内。两头 V 分支、末位自然注意力、受控末段。十色双差，移除 L 的 R .519、.554，T .436、.429。补回 L .502、.483，T .430、.379。L 对 T 及通道错位的优势在两头传入、原生十色、单题和双差都过门。仅支持该强扰动下特定方向起作用。[反例](tests/gpt5/result/p4498/dose/local/cases.csv#L1283)为改写 sandhill amaranth 花果，原首位绿白，完整扰动紫棕，固定 B11 黄白，等幅补回 L 黄白、T 紫棕。无持久、定向、单部位编辑。

**[自然整段](tests/gpt5/result/p4498/signed/local/pairs.csv)和[身份失败](tests/gpt5/result/p4498/collisions/local/cases.csv)。** 保留 signed 的 products.npy、down.npy 共 3,878 处 BF16 名称词片。花果前缀及乘积重算逐位相同。真异名对同属假异名为 65.00%、62.65%，相对绝对值优势区间含零。去掉词形与静态嵌入可预测部分后为 65.88%、64.12%，八项全胜 18/85。全池 170 候选逐方向取首位，两方向两问法均正确 29 种，双成员都对 2/85。全局最大和一一配对也只 12/85。两种苋在改写中首选同一个学名，强制配对后双双配反。停止把跨名识别或一一匹配当作精确地址。

**[逐词片预报](tests/gpt5/result/p4498/token/local/pairs.csv)和[后层条件](tests/gpt5/result/p4498/split/local/pairs.csv)。** bridge 重复切去开发行，保留失败。只读 aligned 的 prediction.npz，已与旧结果三分支前 15 项逐值核对。B11 整段先平均预报两头平均 V 的物种差 .115、.096。旧卡排除整科逐词片预报再平均为 .360、.322，绝对值 .309、.268。D=mΣw(V−T)，T 为开发对齐内容，w 为名内相对权重，m 为名称总量。read 的 selectors.npz 保存实测、先验与预测。split 先扣开发先验分解 w。共用均值 B28/H6 .843、.843，B30/H5 .788、.791，花果差却为 .004、−.037 和 .163、.221。总量 m 的花果差 .202、.180 和 .028、.039。全预测 D 双差 .041、.029，给真实 w、m 升至 .259、.277。全预测 D 乘本题自然 J，预报 P4488 真实替换 V 引起的十色双差 .221、.238，只给开发部位均值 J 后 −.006、.083。未过 .10 和对照联合门。不要将本题真实 J 或注意力记作独立预报。

**恢复和停止条件。** 第 51 节环境依次运行 .venv/Scripts/python.exe -u tests/gpt5/p4498_verify.py 和 tests/gpt5/p4498_complete.py，前者只验核心，后者连同 split。8 个完成、1 个保留失败，另核对 11,738 项，阶段文件 241,569,678 字节。总清单 SHA-256 6f8285455aa5756a06b49af52cb9594c608ae5824a765b767ded4be7209fa32f。D 盘约 108.15 GiB。下一步复用 P4488 的 Q、K、V、m，按部位可见性把查询改变、键和非名称竞争项分开，先验 B28 的总量与 B30 的名内重排，再测早期可见状态能否预报末段 J。保留异名、逆向、词形和等幅控制。勿调原题 K 或重扫 7112、9998。第 60 节材料不足的限制仍在。补新科、同色多邻居和花果真值，跨名与最坏近邻通过后再评估双副本双向重载。

## 62. 花果问题的查询与外部竞争，分清局部交换和整体换值

**2026-12-19 14:23　GPT5。** [P4499](research/gpt5/docs/AGI_GPT5_MEMO.md#L6248) · [本地审计](tests/gpt5/result/p4499/audit.json) · [复算](tests/gpt5/p4499_verify.py)。按用户要求只读查重，无中心登记、上传或归档。AGENTS 第 17、18 条未变。仍为 Qwen3-14B 已见 44 科 85 属 170 种双名称、双部位 1,360 题。21 对花基线全对，果缺独立真值。下文双数是旧卡、改写。R 为相对零差预报的平方误差改善。十色去白中心化，首位另含白。双差是两物种的花减果再相减。没有新盲测。

**[补采](tests/gpt5/result/p4499/field/local)及[分解](tests/gpt5/result/p4499/route/local/conclusion.json)。** 优先复用 field 的 hs0、8、12、15、19、23、26、28、30 末位输入、两头全位置键及实际位置旋转表，按 P4488 record 去开发行。原名称 K、V 和末位 Q 逐位一致，问花与问果前缀相同，复算全名总量最大绝对差小于 5.2×10⁻⁷。按名称与其余位置拆注意力得分时，两项会抵消。固定名称键，交叉花果查询和名称外键后，查询在总量变化上的对称投影 B28/H6 为 .587、.570，B30/H5 为 .756、.665。原先 B28 以外部竞争为主的设想未通过。用旧卡其他科同部位平均查询和本题真实键，名内权重差 R 分别 .589、.398 与 .534、.561。借同属另一个物种的查询也可取得高分，不能当身份识别。

**[实测干预](tests/gpt5/result/p4499/causal/local/pairs.csv)及[范围核对](tests/gpt5/result/p4499/scale/local/pairs.csv)。** 沿用第 61 节 D=mΣw(V−T)。固定接收问题，原模型末位双头减去 D，邻头固定。只在计算 D 时交叉同一物名花果两题的查询和非名称键，测两者都切换相对本题读取的变化 S。实际剂量每题每头匹配，查询组移除和补回对原生 S 双差的恢复 R 为 .602、.638 和 .611、.598，均过外部组和错位对照。原幅查询分量在 S 上的投影 .760、.786，在完整换 V 双差 F 上只有 .090、.121。不能当知识占比。自然到换 V 首位变化 127、103 题，换 V 后再换花果读法 20、29 题，各 680。旧 v 与 own 重算在旧卡有 1 题首位不一致，保留精度对照。改写问 sandhill amaranth，B30 名称总量花 72.08%、果 85.55%，竞争分量反超查询。换 V 后花由绿到黄，交换读取仍黄，果一直白。见[304/305](tests/gpt5/result/p4499/causal/local/cases.csv#L1283)。

**[早期状态](tests/gpt5/result/p4499/early/local/pairs.csv)、[联合预测](tests/gpt5/result/p4499/chain/local/pairs.csv)与[问法校正](tests/gpt5/result/p4499/frame/local/pairs.csv)。** 仅旧卡其他科拟合。名称 B11 逐词片预测 K、V，在实际位置复原旋转，读完问题的末位 hs23 估计 Q、logit(m) 和导数 J。未借本题真实后层量。D 双差 R 从 P4498 的 .041、.029 提高到 .089、.060，反向查询 −.213、−.084。原生换 V 十色双差预测仅 .019、.076，未过 .10 及各对照共同门。只补真实 J 为 .223、.230。只补真实 V 时 D 双差 .329、.212，十色 .075、.214。仅平移问法输入未过。固定链路 D，同问法其他科重估接收量，Q 合并两头相对同问法均值 R .538、.549，十色双差仍 .019、.056。真实后层诊断不计提前预测。

**恢复与下一步。** 第 51 节环境运行 .venv/Scripts/python.exe -u tests/gpt5/p4499_verify.py。七阶段同机复算，另核 8,654 项，总清单 SHA-256 2ff34fa5409b3d1356ad0d7f04ddecab6d88e5bee223f402be49e4dacf03da31。D 盘约 107.92 GiB。复用 chain.assemble、early.observations、P4494 reverse 与 P4491 实测，按科拆分 F−JD、J(D−D̂)、(J−Ĵ)D̂ 及交叉项，交换分解次序并比较真异名与同属假异名，查最坏近邻。优先检验真实可达方向上的末段响应与 V 误差，保留原生及精度对照。暂停重复换整体注意力、只平移问法均值及单扫 9998。第 60–61 节新科多邻居材料限制、双副本同新色重载门不变。

## 63. 早期名称投影可以复现部分颜色变化，不能据此选中物种

**2026-12-19 14:43　GPT5。** [P4500](research/gpt5/docs/AGI_GPT5_MEMO.md#L6348) · [本地清单](tests/gpt5/result/p4500/audit.json) · [复算](tests/gpt5/p4500_verify.py)。AGENTS 第 17、18 条无变化。按用户要求仅只读查重，跳过中心登记、上传和归档。沿用第 62 节 Qwen3-14B 已见 44 科 85 属 170 种 1,360 题，仅 21 对花基线全对，果缺独立真值。双数依次为旧卡、改写。R 比较相对零变化预测的平方误差改善。双差为两物种各自花减果再相减。十色去白中心化，首位含白。已见数据，未改参数。

**[误差分解](tests/gpt5/result/p4500/ledger/local/conclusion.json)与[早期名称原场](tests/gpt5/result/p4500/capture/local)。** P4499 双差误差中先校正传入 D，其有符号投影 .266、.219，先校正末段 J 再校正 D 则 .620、.628。全 24 序平均 V .395、.393，J .366、.380，不能唯一判定主因。复用 capture 的 n8、n12、n19、n23.npy 共 3,878 个名称词片和 rows28、rows30.npz 的 Q、K 原生行。hs23 指 B23 前，直接用目标 RMS 与 V 行读同属物种平均 V 差，B28/H6 为 .653、.648，B30/H5 为 .503、.500。相同操作在 hs8、hs12 为负。

**[提前预报](tests/gpt5/result/p4500/projection/local/pairs.csv)与[原模型回放](tests/gpt5/result/p4500/replay/local/conclusion.json)。** 取 projection 的 forecast.npz 中 res23。只用旧卡其他科对早期真实行预测漏掉的部分做核岭校正。名称 hs23 估计 K、V，末位 hs23 估计 Q，按真实位置算名内分配，m 和 Ĵ 沿用 P4499。D 双差 R 从 .089、.060 提至 .336、.232，但旧卡对纯回归优势不足。用 Ĵ 预报十色双差 .060、.207，借真实 J 得 .588、.550。[三供体拟合](tests/gpt5/result/p4500/reachable/local/pairs.csv)只有 .037、.160。把同一预测 D 在原模型两头实际减去，原生单题 .924、.889，物种差 .824、.724，双差 .739、.678，均过 B11、纯回归和直接行对照。只更新 V 得双差 .660、.617。另匹配真实剂量 .767、.787。实际换 V 改变 128、103 题首位，预测回放复现 96、77 题，另引起 14、28 题变化。旧卡精确重建 D 仍有 1 题首位不一致。使用真实下游状态的回放不能算独立预报。

**[同色异名](tests/gpt5/result/p4500/neighbors/local/pairs.csv)与[互选](tests/gpt5/result/p4500/consensus/local/pairs.csv)。** 只读 P4491 matched 的 aliasN、otherN。原生真别名比同属假别名干预更近仅 680/1,360。预测谁更近从 53.09%、53.24% 提至 73.24%、67.50%。相同分数用于身份，同属选择真别名仅 49.49%，同参考花色池首位 14.63%，170 候选 8.09%。各候选按各自科拟合，固定池诊断。要求 B11 乘积和预测 D 同时双向互选且跨问法、部位一致，170 个学名只接受 4 个，2 个认错同属植物。完整属 0/85。[例](tests/gpt5/result/p4500/replay/local/cases.csv#L1285)为 sandhill amaranth，花绿变黄、果白不变，但[本种学名干预距离](tests/gpt5/result/p4500/alias/local/cases.csv#L1285) .470，同属另一学名 .442。[新法](tests/gpt5/result/p4500/neighbors/local/cases.csv#L4005)预报后者更近，扰动排序对，身份错。

**恢复与下一步。** 第 51 节环境运行 .venv/Scripts/python.exe -u tests/gpt5/p4500_verify.py。intervene 误把旧对照路径指到新输出，B28 中止，仅用 replay。采集时另有一次重复启动被锁拦截。八完成一失败，同机复算另核 6,722 项，清单 SHA-256 6bc6a77770d7322f06eeb702da9867e4dc2d081013f6395539b5ade7f279e731。D 盘约 107.65 GiB。优先把同一名称从早期残差到两头 V 的增量按注意力、MLP 和 RMS 分开，追踪能区分同色物种又跨名保留的分量。固定预测 D，隔离本题与错配接收状态的贡献。停做仅增加供体、按颜色距离定位、同池调阈值或单扫 9998。补新科、多个同色邻居与花果参考，沿用第 60–61 节保护门和双副本同新色重载验收。

## 64. 给花和果相同的双头减量，部位差仍在，身份保护仍失败

**2026-12-19 15:01　GPT5。** [P4501](research/gpt5/docs/AGI_GPT5_MEMO.md#L6409) · [八阶段清单](tests/gpt5/result/p4501/complete.json) · [核心复算](tests/gpt5/p4501_verify.py) · [完整核验](tests/gpt5/p4501_complete.py)。第 17、18 条无变化。按用户要求只读查重，无中心登记、上传或归档。沿用第 63 节 Qwen3-14B 双名双问法已见材料，44 科 85 属 170 种、1,360 题。21 对花基线全对，果无独立真值。双数为旧卡、改写。双差为两物种各自花减果再相减，十色去白再中心化，R 为相对预测零变化的平方误差改善。只有固定两头的激活干预，未编辑权重。

**[接收端](tests/gpt5/result/p4501/receiver/local/pairs.csv)、[四格干预](tests/gpt5/result/p4501/cross/local/pairs.csv)与[分组](tests/gpt5/result/p4501/joint/local/pairs.csv)。** 固定 P4500 的预测 D̂，换接收题为同属另一种，实际十色效应单题 R .805、.811，双差 −1.699、−1.096。独立交叉接收物种、接收部位、传入物种和传入部位。对按公式重建的 D，双差在接收部位项的有符号投影 .937、.928，接收物种项 .533、.427，传入物种项 .467、.573。两个维度不能相加。含白、去白、两精度和三种输入分组结果一致。B34 第 9998 单元响应接收部位项 .902、.903，只是随动证据。不能归为单元独占或知识比例。

**[先平均再实测](tests/gpt5/result/p4501/mix/local/conclusion.json)与[风险](tests/gpt5/result/p4501/risk/local/pairs.csv)。** 只在 B28/H6、B30/H5 末位减去 D，其他接收题路径仍在。固定物种、名称、问法，让花果使用同一 D 均值，原生双差恢复 R .851、.848。改为固定部位平均物种仅 .201、.171。预测 D̂ 对应 .838、.894 和 .256、.285。按 own 锚点计，花果均值复现 114/127、86/103 次首位变化，额外各 6 次，共 42 题不一致，涉及 38/85 属，稳定子集仍为 9/21。若用 v 锚点旧卡分母为 128。例见 [Oncosiphon](tests/gpt5/result/p4501/mix/local/cases.csv#L386)，原花色均稳黄。旧卡问 O. suffruticosum 的花，学名下原黄、own 黄、truePart 白，俗名 shrubby mayweed 三者均黄。

**[名称原场](tests/gpt5/result/p4501/field/local)与[逐层分解](tests/gpt5/result/p4501/source/local/pairs.csv)。** 通过 p4501_field.state(k) 读含开发行的 4,926 个名称词片，偶数 2l 对应块前，奇数为注意力相加后，0–60。四个旧截面直接引用 P4500。B12–22 只加 MLP 分子增量不能恢复差异。固定真实晚层注意力重新算开发对齐参考后回放，hs23 用自身归一化对 v 的双差 R .779、.805，冻结 hs12 分母 −.454、−.527，用开发平均增益比 .714、.742。相对 hs12→hs23 的效应变化，同步归一化并匹配两头步长，MLP 方向 .724、.664，注意力方向 −.618、−.550。这是晚层方向检验，不能推出上游注意力无用。

**[异名限制](tests/gpt5/result/p4501/identity/local/pairs.csv)和恢复。** B12–22 名称 MLP 增量做跨名余弦匹配，属内八项全胜 8/85，全池 170 候选双成员全对 1/85。32 属至少一种问法两两配对总和排反，加行列偏置必保留该错序。不要再用行列校正或颜色距离作单物种地址。按第 51 节环境依次运行 p4501_verify.py 和 p4501_complete.py。同机复算并另核 1,536 项，完整清单 SHA-256 2dcde478c2c9ce266a5a43f21969b1bfe064ee75d95b565846896909a81b4317。D 盘约 104.81 GiB，field 复用引用于 2027-01-18 复查。

**继续。** 固定 truePart、predPart，对读 mix 的 d28、d30、pin28、pin30、scores 和 risk 反例。先用 P4494 reverse 的 full、no34、noS 定位部位和首位分歧，旧七单元省略只存特定方向。再交叉真实接收状态，分开 B28 前末位已有的部位信号、后续重读和 B34 MLP，匹配剂量移除与补回。跨名定位转到可改变配对总和次序的条件交互。第 60 节材料缺口、新科双参考和多同色近邻保护、双副本同目标新色重载验收均保留。

## 65. P4502　花与果的问题在哪一步分开（2026-12-19）

只读中心查重，按用户要求未登记、上传或归档。Qwen3-14B 原 85 属 170 种 1,360 题，原生 BF16 与 B28 起末位 FP32，已见题，花基线稳定 21 属，果无真值。问 Oncosiphon suffruticosum 的花，旧卡学名下原黄、各自减量黄、共用减量白，换俗名全黄。两处干预始终只检验单次前向。未做参数编辑、重载、新科盲测或容量外推。

**[受影响题](tests/gpt5/result/p4502/stability/local/cases.csv#L388)与[预警](tests/gpt5/result/p4502/warning/local/pairs.csv)。** 原生各自与共用的 42 道首位分歧，按自然导数只命中 13 道。提高末段精度有 22 道，仅 12 道同题同向。按其余科各问法的首二差 20% 分位数可在 275/1360 道中找到本批全部 42 道，导数修正无增益。仅用于排复核顺序。

**[接收路径](tests/gpt5/result/p4502/channel/local/pairs.csv)及[读前文分段](tests/gpt5/result/p4502/windows/local/pairs.csv)。** 保持同一物种同一问法花果共用头减量，交叉 B28 前末位、之后非末位 K/V 与头对原值。入口主效应的原生十色双差恢复 R .798/.817，后续重读 .391/.359。固定晚层前文与头对，进一步拆入口变化，B0–11、B12–22、B23–27 末位读取前文的 R .045/.021、.201/.177、.875/.906。两级各过 32 格，分母不同。B12–22 名称位置贡献与 B23–27 末位读取分别核算。

**[五层键值交换](tests/gpt5/result/p4502/keys/local/pairs.csv)及[示例](tests/gpt5/result/p4502/keys/local/cases.csv#L388)。** 固定 B0–22 和 B28 后的前文、头对，只验证按公式重建的共用减量。B23–27 仅换非末位 V，对五层全换造成的原生十色双差变化恢复 R .802/.791，仅 K .013/.088。V 在 16 格均优。只换 B25 的 K 和 V 为 .248/.288，已有另四层切换时 B25 增量 .621/.642。五个单层各自均未通过充分性。keys 的 scores.npz 有自然和共用两组各 14 臂，组内 0/1/2/3 为未换、全换、仅 K、仅 V，4–13 按 B23 至 B27 各一对只换该层和只留该层。逐题与 B25 结果复用这些文件。

**[B34 双向置换](tests/gpt5/result/p4502/transfer/local/conclusion.json)与[白色读出](tests/gpt5/result/p4502/white/local/conclusion.json)。** B34 前馈整层在两目标的花果差与双差都优于错位，但没有主导。单元 9998 去白后两目标均 0/16 通过。自然与共用之间跨精度同向变化 200 道，整层、9998、错位单列两方向同时且两精度都跟随的分别 41、13、0 道，13 道全涉及白色。各自与共用的 12 道对应均 0。此处双向指交换激活，尚未检验持久改写。

**恢复。** routes 完整采集在双差汇总时报维序错误，保留原失败索引和分数，读取修复后的 channel，不重跑。block 查重后未启动，改用 transfer。依次运行 [p4502_verify.py](tests/gpt5/p4502_verify.py) 与 [p4502_complete.py](tests/gpt5/p4502_complete.py)，同机复算另核 2,268 项。[总清单与回执](tests/gpt5/result/p4502/complete.json) SHA-256 071d6f988ade661fedebe42ba548fb4b829408bef2b7afd6d86d411e5b37ccfe。D 盘余约 104.8 GiB。

**继续。** 先用 keys 的单换与留一格冻结预测目标。沿 B25 和其余四层的组合，分别测差异部位词、后继相同词的 V 与 K，分歧前相同前缀作零差校验。定位到 KV 头与输出列，匹配剂量和错头对照，同时预测异名、改写和同色近邻损伤。若仅泛白或按题面命中则停止向参数编辑推进。维持第 60 节新科花果双参考与双副本重载验收缺口。

## 66. P4503　B25 的部位输入与物种识别（2026-12-19）

Qwen3-14B，P4502 已见 85 属 1,360 题，开发另 47 属 376 题。查重后仅本地执行。F 为自然头基准减花果共用减量后的分数，按花果差及同属双差分别计。以下双数为旧卡、改写的原生去白同属双差。其余四层指 B23、24、26、27。

**[交互](tests/gpt5/result/p4503/interaction/local/pairs.csv)、[来源](tests/gpt5/result/p4503/split/local/pairs.csv)及[组别](tests/gpt5/result/p4503/groups/local/pairs.csv)。** 只按其他科拟合 B25 放大系数 R .054/.068。其余四层已交换时，只换 B25 前文 V 对该层 K 与 V 全换的 R .657/.740。只换部位词 V 对前文全 V 的 R .659/.710。开发科按 B25 输出投影长度预选 G6、G3，G7 错组，H32 为 G6 内首选。两组合用对全 V 的 R .635/.722，单换、留一、对照合计过 16/16 格，G6 单组 6/16，H32 单头 0/16。每一级更换目标，不能连乘。末位响应和颜色事实存储分开记。

**[异名](tests/gpt5/result/p4503/address/local/pairs.csv)与[换位移](tests/gpt5/result/p4503/bridge/local/pairs.csv)。** 用 B25 的 V 变化花果差做物种跨名严格互选，0/85。保持接收题不变，同种异名位移对同属错配的增益 .042/.023，区间跨零。其他科同部位平均位移仍得 R .551/.626，末位 FP32 复算为 .861/.867。Oncosiphon suffruticosum 学名花旧卡，四层已换且共用减量。原黄，传同物异名、同属错配、异科均值都转绿。不能将变色当作找到物种地址。

**[直接联合验证](tests/gpt5/result/p4503/partners/local/pairs.csv)和[反例](tests/gpt5/result/p4503/impact/local/cases.csv#L1581)。** B25 仅部位词 G3、G6 的 V 对完整 V 的 R .625/.715，按预定非劣界过 16 格。前后两侧对条件性的贡献未见一侧稳定主导。共用减量下 488 次变化复现 447 次，另增 13 次，共 54 题分歧，涉及 40 属，26 题跨精度同一分歧。未证明无损，不能报成编辑正确率。不要据此写权重。

**复用入口。** split/local/h25.npy 四列依次是 B25 原背景不换、原背景换前文 V、四层切换背景不换、四层切换背景换前文 V，均在 O 前。select/local/output.npy 是 B25 的 O 权重。两者为 BF16 位模式，用 f64 解码。groups、bridge、partners 的 scores.npz 以各脚本 NAMES 为准，前 16 臂不减量，后 16 臂共用减量。positions 在进入 GPU 前中止，用 split 与 engine，禁用旧 runner。 执行 [p4503_verify.py](tests/gpt5/p4503_verify.py) 从头核验。8 阶段同机复算，另外核 2,224 项。[清单与回执](tests/gpt5/result/p4503/audit.json) SHA-256 0cf6fdd838960cf30282f51be724ebdddd574b9a51d21651d5efded7513ea794。D 盘余约 104.6 GiB。

**继续。** 冻结同一部位信号，交换接收端的物种和名称。分离 B23 前末位、后续物名位置、B28/H6 和 B30/H5 天然值。优先复用 bridge、partners、impact，核对完整 85 属和 26 道跨精度同向分歧，按同色错配和同物异名比较额外预测力。需要新科复现，保持第 60 节材料、双向同新色与重载保护要求。

## 67. P4504　物名读取的相对效应与单题偏差（2026-12-19，半段交换、568 道分歧及抵消比例已由第 68 节更正）

**2026-12-19 17:43　GPT5。** [P4504](research/gpt5/docs/AGI_GPT5_MEMO.md#L6633) · [总清单](tests/gpt5/result/p4504/complete.json) · [核心复算](tests/gpt5/p4504_verify.py) · [补充核验](tests/gpt5/p4504_complete.py)。复用 44 科 85 属 170 种两名称两问法花果 1,360 题，21 对原模型花色全对，果缺独立参考。Qwen3-14B 单卡。已见材料。仅只读查重，无登记、上传或中心归档。AGENTS 第 17、18 条未变。R 相对零预测，双数按旧卡、改写。双差为两同属物种各自花减果再相减，默认原生去白十色。十一色另计首位。

**[旧反例](tests/gpt5/result/p4504/risk/local/cases.csv)与[三处交换](tests/gpt5/result/p4504/routes/local/pairs.csv)。** P4503 的 54 道只补其他位置、只补其他组、任一可补、任一不能补依次 23、12、5、14，原其余题又增 20、36 道。B23、24、26、27 末位仍读另一部位，B25 加入其他科相同问法和部位的平均位移，组内四名称固定。g(D) 为加前减加后，D 为 B28/H6 和 B30/H5 的名义减量。交叉 B23 前末位 E、之后读的前文 C、两头及右邻天然值 P。不减量的 g(0) 中 C 主项 .843/.871，等长 .828/.845，过 16/16。E、P 均未主导。[均衡其他背景](tests/gpt5/result/p4504/identity/local/pairs.csv)后 C 的花果响应跨名四向互选 1/85、5/85，花色稳定子集均 0/21。9998 同口径 3/85、2/85，只读激活，原因果边界见第 65 节。

**[独立减量](tests/gpt5/result/p4504/fixed/local/pairs.csv)与[分段交换](tests/gpt5/result/p4504/suffix/local/pairs.csv)。** 两种共用 D₂ 对逐种花果共用 D 的 g 恢复 .765/.840，但对交互 g(0)−g(D) 仅 .166/.212。固定 E、P，N 为起始到物名末尾，S 为其后到答案末位之前。以换全 C 的效果为目标，不减量只换 N 双差 .843/.830，S .518/.546，N 过 16/16。同属共用减量 N .852/.836，交互 N 仅 4/16。若重新以完整物种差为目标，E、N、S、P 及奇阶余项均未单独主导。

**[关键反例](tests/gpt5/result/p4504/endpoint/local/cases.csv#L1748)和[误差分解](tests/gpt5/result/p4504/energy/local/pairs.csv)。** O. suffruticosum 与 O. piluliferum 学名都长 9 个词片。前者旧卡学名花题，不减量，加提示后首位绿。换 N 黄，换 S 黄，两个都换反而绿。只换 N 对换 C 有 568/1,360 道首位不一致。计全十一色两端、去白单题提示响应、再减同属、再取花果双差，R 依次 −.715/−.782、−2.595/−2.190、.773/.780、.843/.830。物种相减抵消当时剩余误差能量的 94.4%/93.6%。双差高分不支持单题编辑。单题与双差须分开判断，禁止仅凭后者推进权重写入。

**恢复与继续。** dose 的逐位平均假设错误，改用 fixed，cancel 表头键冲突，改用 energy。按顺序执行 verify 和 complete。7 个完成、2 个技术失败，另核 1,560 项。总清单 SHA-256 fb526d28e11d7b274371c9e702988ee28f204ad1dd5602c88c1489e7a7efac99。suffix 的 scores.npz 每两列为加提示前后，SPEC 指定 E、P、D、S，用 cube 还原 N，endpoint 中黄减绿与 9998 均有逐题值。下一步先复用三者及 energy，在不使用测试答案的情况下预报两种同向误差。分开查 B23–27、B28–39 物名与后文状态的一致性，比较独立换、联合换与从物名向后重算，另设错位、等长、同种异名和同属错配。单题、首位和异名选择性必须共同改进。保留第 60 节新科花果双参考、双副本同新色与重载保护缺口。

## 68. P4505　物名交换的部位更正与原题对照（2026-12-19）

**2026-12-19 18:04　GPT5。** [P4505 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L6716) · [总清单](tests/gpt5/result/p4505/audit.json) · [同机复算](tests/gpt5/p4505_verify.py)。沿用 Qwen3-14B 44 科 85 属 170 种 1,360 题，仅 21 对花题基线全对，果无独立参考。仅只读查重，未登记、上传或中心归档。AGENTS 第 17、18 条未变。下列双数为旧卡、改写原生去白十色 R，分数相对零变化，首位按十一色。无新盲测。

**[更正范围](tests/gpt5/p4504_bank.py#L95)。** P4504 覆盖后文时漏掉四层的部位位，异或 2 应为异或 6，单换 N 或 S 会额外撤销 B23、24、26、27 的花果切换。旧版只用未触发覆盖的臂作对照，没查出来源错误。P4504 的 routes、fixed、identity、risk 仍可用。suffix 仅原来不换后文来源位的 16 臂可直接复用。P4504 的 endpoint 和 energy 只留作混杂反例。

**[原条件修正](tests/gpt5/result/p4505/compare/local/cases.csv#L1748)。** repair 同次执行 16 个有错条件及 16 个修正条件，所有旧错误条件原生前 15 项、9998 与末段 FP32 重现最大差为零。用 repair.merged() 拼回完整无错设计。旧卡 O. suffruticosum 学名花题不减量、加部位提示，原先绿黄黄绿改为四个绿。以两段交换为目标，N 单题反应从 −2.595/−2.190 改为 .721/.729，双差 .818/.796。误差共同项占比 31.5%/24.4%。首位分歧 568 改为 126。完整物种差的 N 主项从 0/16 改为 13/16。撤回“单题不及零预测”和强抵消的旧解释。只加后文 V 时剩 57 道分歧。不要把这组数和原始问答混用。

**[不加提示的原题](tests/gpt5/result/p4505/report/local/pairs.csv)与[逐题](tests/gpt5/result/p4505/report/local/cases.csv#L1748)。** 取消四层花果切换，不加 B25 位移，放开两对头，保留进 B23 的接收末位 E。以同属另一植物的天然分数变化为目标，仅改从开头到物名末词片 N，单题 .897/.853，首位仍有 123 题不符。N 加物名后、末位前的 V 为 .977/.961，剩 62 题。换完整前文 C 为 .984/.986，剩 42 题。原首位不同的 370 题中分别复现 267、321、334 题，另增 20、13、6 题变化。固定两对头后 C 的分歧升至 133。实测 N 和 S 的分数变化相加预测 C，单题 .958/.930，仍有 92 题首位不符。N+V 原题严格异名互选 3/85、2/85。天然状态按科留出预报修正后共同项未过。没有单物体参数编辑或容量证据。

**入口与止损。** windows、alias 在压力条件。plain 采集完整，导出标签异常。joint 的两类判据列名冲突。均保留失败状态，读取 report 的 plain 字段和独立两列。原始题数组在 plain/local/scores.npz。每个方案两列依次固定、放开，按 plain.get 和 TEST 映回接收行。仅运行 p4505_verify.py 复核，同机另核 994 项，清单 SHA-256 2c5c268f40b9282fe10498fcaea375ed4408a8162e144632efe083572bc7db51。后续先按原题核 42、62 道分歧的交集与首二差，再锁定 E 的来源、两目标头及各右邻的独立作用、后文具体 V 组与 O 列。保留等长、另一问法、同种异名、同属错配。按第 60 节补新科花果双参考。异名不能可靠选对时停止参数编辑，保留同色双向重载保护门。

## 69. P4506　原题的末位、双头与后文部位词（2026-12-19）

**2026-12-19 18:30　GPT5。** [完整记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L6805) · [清单](tests/gpt5/result/p4506/audit.json) · [同机复算](tests/gpt5/p4506_verify.py)。受信中心初次查重未连通，自动审批拒绝了传送计划元数据。随后用户授权本轮免查重并完全离线，未登记上传归档。例外只适用于本轮。AGENTS 第 17、18 条不变。Qwen3-14B，P4505 原题 44 科 85 属 170 种 1,360 题，稳定花色 21 对，果无独立真值。无新盲测。双数为原问法及改写的原生去白十色单题 R，首位用十一色。

**[交集和首二差](tests/gpt5/result/p4506/overlap/local/conclusion.json)。** A 供物名，B 供进入 B23 的末位 E。后文 (K,V) 分别用 (B,B)、(B,A)、(A,A) 为 N、NV、C。和 A 自然答案有 123、62、42 道分歧。NV 和 C 交集 31 道，从 NV 补 K 恢复 31 道，新增 11 道。C 有 40/42 的目标首二差≤.25，稳定花题 0/168。按交换后的分差抽查最小 20%，NV 覆盖 57/62，C 41/42 但改写事件数不足，不作安全证书。overlap、risk 按 B 编号，其他按 A 编号。切换顺序用 XOR 2。

**[末位与头](tests/gpt5/result/p4506/replay/local/conclusion.json)。** 在 A 前文上，分别从 B21、22、23、24、28 开始接入 B 天然末位并重算，首位分歧 31、42、42、55、205。B22 与 B23 只重合 25。固定 B23 来源后，两目标头 B28/H6、B30/H5 固定为 B 的天然值对四头全固定减全自由的变化 R .965/.957，两右邻 .120/.157。双目标头会把分歧从 42 增至 124。单头强主导均未过。B28/H7 反向幅度对照 p99 超限。双头对四头的 B34/U9998 变化 R .981/.976。[wild sage](tests/gpt5/result/p4506/unit/local/cases.csv#L843) 的 u 均 −28.375，四头固定从蓝转紫仅原生成立。全组 u 逐位相同仍翻转 3 道，末段 FP32 复现 1 道 [Pulicaria arabica](tests/gpt5/result/p4506/counter/local/cases.csv#L160)。没有直接检验 9998 的中介比例。

**[后文分解](tests/gpt5/result/p4506/suffix/local/conclusion.json)与[交集直接干预](tests/gpt5/result/p4506/cross/local/conclusion.json)。** 对 NV−N，部位词 V 单换 .782/.768，B23–27 后文 V 单换 .798/.834，均 16/16。交集 .666/.661，其他三块联合 .593/.670，交集强主导仅 4/16，均为原问法双差。只改交集后 96 题分歧。早段部位词的花减果响应同种异名比同属错配更近，四向全对 0/85、4/85，稳定均 0/21。B34–39 占局部 O 列写入强度和 89.1%/85.3%，后文 V 对全段效果 R 仅 .099/.069。局部强度不能选编辑参数。

**复用与继续。** entry 因 FP32 索引接收 BF16 失败，读 replay。suffix、replay、cross 的原生前 15 项、9998 和末段 FP32 参考最大差 0。每阶段用 offline_plan.json、local_scope.json 及 local/selection.json 的 arms 还原条件。复算仅运行 p4506_verify.py，清单 SHA-256 b6b021c75465cf48072bd70f2b1d23b951ca11ad20177c9f1d086d368c2be48b。下一步按科检验 B19–23 末位与 B23–27 部位词处 Q、物名 K/V 和残差来源，先预测异名优于同属错配及双头响应。不得把等长或同题重放当作新确认。用 9998 恢复与反向单元复刻区分中介和旁路。保留第 60 节新科双参考要求。跨名称寻址未过前停止参数编辑，两个目标均未闭合。

## 70. P4507　上游寻址和 9998 双向中介检验方案（2026-12-19，已由 P4508 执行）

**2026-12-19 18:45　GPT5。** [方案与门槛](research/gpt5/docs/AGI_GPT5_MEMO.md#L6881) · [拟用协议](tests/gpt5/result/p4507/engineering/proposed.json) · [九个脚本及工程检查](tests/gpt5/result/p4507/engineering/checks.json)。按用户要求跳过中心归档。上次免查重限 P4506。本次查重方式待确认，未联系中心、未跑模型或旧数据新统计。仅 CPU 合成夹具 320 + 240 项复算一致。没有 P4507 实测结果。AGENTS 第 12、17、18 条不变。

**恢复入口。** 确认查重处置后复用 [probe](tests/gpt5/p4507_probe.py) 一次采集，接 [predict](tests/gpt5/p4507_predict.py)、[identity](tests/gpt5/p4507_identity.py) 和 [verify](tests/gpt5/p4507_verify.py)。当前真实执行入口按第 6.2 节检查回执。若另获离线授权，须限定范围并核对本地方案、脚本、输入和产物哈希，不沿用旧豁免。P4506 清单不变，原题 1,360 道仍为开发集。先核五个锚点、两精度与实际剂量。给双头固定与自由两状态互换 9998 的乘积，检验蓝紫等去白差异能否复刻和恢复。另用 B19 至 B27 已指定位置预测双头响应并区分同属同色的两个物种，按科隔离。跨名称识别失败则停止参数编辑。沿用第 60 节新科双参考和同色双向保护要求。

## 71. P4508　9998 的白色效应、其他单元与跨名称识别（2026-12-19）

**2026-12-19 19:00　GPT5。** [完整研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L6910) · [总清单](tests/gpt5/result/p4508/complete.json) · [示例与分层](tests/gpt5/result/p4508/summary.json) · [复核](tests/gpt5/p4508_verify.py)。在 P4507 说明仅余查重处置后，按用户再次要求跳过中心归档并继续，本次理解为仅本轮完全离线执行。无中心查重、登记、上传或归档。AGENTS 长期规则不变。本机 Qwen3-14B 既有 44 科、85 属、170 种、1,360 题。无新盲测、权重编辑或重载。P4507 九个脚本未变，checks.json 的正确 SHA-256 见 P4508 勘误。

**[双向实测](tests/gpt5/result/p4508/probe/local/conclusion.json)。** 在自由与固定 B28/H6、B30/H5 之间只交换 B34 的 9998 乘积。两末位、两精度、两问法、单题和同属花果双差、复刻和恢复共 32 格。白对其余 R .451 至 .623，32/32 过等量对照，去白 0/32，十一色 2/32，强主导均 0。原末位跨精度一致的换色中，单元双向复现涉及白色 5/32、其他 0/56。同属末位 5/34、0/59，两组命中重合 3 道。稳定花题 168 道无可检验的首选翻转，连续白色效应 8/8，去白 0/8。21 对中 14 对参考白。全部非白参考 49 对 392 题仍有白色相对分数效应。

**[wild sage](tests/gpt5/result/p4508/cube/local/cases.csv#L2203)。** 材料参考黄，改写题原答紫，换入 bulangan 进入 B23 的末位后答蓝，固定双头后紫。双精度均只有交换其他 B34 MLP 乘积、保留 9998 才能在两类单独乘积处理间实现该题双向互换。两答都错。四头对照提高精度后仍蓝。[八条件分解](tests/gpt5/result/p4508/cube/local/pairs.csv)的原末位原生去白单题有向投影，依次为原问法和改写，9998 .017/.020，其他乘积 .437/.446，入 MLP 前残差 .546/.534。双差后两项接近各半。投影不代表事实存储份额。

**[早段预报](tests/gpt5/result/p4508/predict/local/pairs.csv)和[身份](tests/gpt5/result/p4508/identity/local/pairs.csv)。** 仅取 B19、21、22、23、25、27 可见信号，其他科原问法训练。read 单题双头 R .116/.117，双差 −.186/−.010。[直接拟合双差](tests/gpt5/result/p4508/direct/local/pairs.csv)提至 .044/.049，去白 .053/.089，均未过。花色题一对一强制配对可达 59/85、61/85，独立四向全对仅 11/85、14/85。用[其他科十近邻校正](tests/gpt5/result/p4508/guard/local/pairs.csv)仅 12/85、17/85，稳定 2/21、1/21。按科留出仍为已见材料开发。

**复用和停止条件。** 主数据在 tests/gpt5/result/p4508/probe/local，六个 B*.npz 为天然早段读数，条件顺序见 selection.json。依次运行 p4508_local.py audit、p4508_cube.py verify、p4508_contrast.py verify、p4508_guard.py verify、p4508_verify.py 复算。contrast 计数检查失败，成功结果在 direct。重复估计数组清理见 contrast/cleanup.json。总清单 SHA-256 783834dbf8dabb7deb9eb2f08c4c0b37b9df0d6efd7a8b3a8c4be1be1d74e51f。

**后续。** 9998 留作白色对照，停止重复扫描单元剂量和以双头响应替代身份识别。先按第 60 节准备未见科、双名称与花果双参考，控制白色比例、歧义与原答正确性。复用旧场发现 B34 之前的残差来源及其他 MLP 候选列，优先验证对非白部位差的增益和同属误伤。未通过跨名独立寻址和部位预测前不写权重。两副本同色双向编辑、重载保护以及百万规模容量仍待验证。

## 72. P4509　双头后的 MLP 写入和 B34 非白颜色单元（2026-12-19）

**19:18　GPT5。** [详细记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L6970) · [主清单](tests/gpt5/result/p4509/audit.json) · [含补充分析的总清单](tests/gpt5/result/p4509/complete.json) · [案例](tests/gpt5/result/p4509/examples.json)。按用户要求沿用离线执行，无中心查重、登记或归档。AGENTS 第 12、17、18 条不变。Qwen3-14B，P4508 原末位，已见 44 科 85 属 170 种 1,360 题。无新盲测或参数编辑。

**[上游写入](tests/gpt5/result/p4509/scores/local/pairs.csv)。** 固定 B28/H6 和 B30/H5 到同属另一种同部位的自然值。把 B34 入 MLP 前的末位差分成两头直接 O 写入、B28–33 六层 MLP 写入和其他注意力含舍入。分别在 B34 加给原状态并重算对双头处理的去白十色 R，依次为 .126–.355、.782–.919、.013–.035。B31–33 合用 .621–.780，B28–30 合用 .237–.326，前者剂量也高，不能宣称原位必要性。spiny fiddlewood 果色红转蓝，[逐题](tests/gpt5/result/p4509/scores/local/cases.csv#L87) B31、32、33 单层均红，三层一起蓝。retama prieta 则单用六层不能复现黑色，直接两头可复现。均无果色真值。

**[B34](tests/gpt5/result/p4509/field/local/pairs.csv)。** 按下投影列与去白读出对齐强度排，排除 9998。第一名 1703 单独未过。前 128 个对其余 17,407 个乘积交换的 R .737–.851，双向和等幅错向、重标列范数与随机对照通过。首选双向仅 3/88，均为果题。[异名](tests/gpt5/result/p4509/secondary/local/pairs.csv)四向花题只对 3/85、1/85。根据 P4493 和首轮响应事后选 8362、7339、15391，对前 16 个 R .598–.767，对除 9998 外整组 .569–.629。后者未过强主导。[代数分解](tests/gpt5/result/p4509/bridge/local/pairs.csv)指向三个单元的上投影，含归一化和舍入误差核算，未干预 gate/up。

**复用。** field 的 step28–34、x、gate、up、product、direct 和 rank 可复算原生来源。split 的 source、cells 各 32 条件，核对顺序用 offline_plan.json。复核运行 tests/gpt5 下 p4509_field.py verify、p4509_secondary.py verify、p4509_split.py check、p4509_scores.py verify、p4509_verify.py 及 verify_p4509_bridge.py verify。总清单 SHA-256 36f6d50e855517783b0b6f505b2aa6cf0a0099af91075575eff8e98555bf7d9a。[52 种候选表](tests/gpt5/result/p4509/review/review.csv)按第 60 节历史排除范围，四个同色对子，无三物种组。仅 Saururus cernuus 匹配本地 AusTraits 果色行，未达到新科双参考门。materials 是未完成的旧计划。

**下一步。** 不重做 B34 末位差的整组搬运。在 B31–33 原位置按投向三行上投影的静态关系选列，先预报再阻断与恢复，区分门、上投影、剩余路径及同色误伤。跨名称识别和部位预测未通过，停止参数编辑。独立新科、花果双参考和同色双向重载验收仍缺。

## 73. P4510　B31–33 原位干预、B34 上投影与跨名称断点（2026-12-19）

**19:40　GPT5。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7029) · [九阶段清单](tests/gpt5/result/p4510/audit.json) · [实例原分数](tests/gpt5/result/p4510/examples.json)。按用户要求本轮继续全离线，无中心查重、登记和归档。AGENTS 第 12、17、18 条未变。P4508 原题 Qwen3-14B，44 科 85 属 170 种 1,360 题，已见。三次 CUDA 串行。原生与尾段 FP32 复用分数最大误差 0，同机汇总复算和 470 项独立公式检查通过。未改权重，无新盲测。

**[原位置](tests/gpt5/result/p4510/scores/local/pairs.csv)。** F 原模型，T 为同属另一种同部位的 B28/H6、B30/H5 末位头输出。B31、32、33 分别取 F、T 原始乘积做双向复刻与恢复，随后逐层重算。三层全换对 T−F 去白十色 R=.621–.784。给定两端乘积差，三层下投影直达 B34 三单元的静态公式对其乘积变化 R=.976–.983，不能据此从物名预测。[等幅对照](tests/gpt5/result/p4510/comparison/local/pairs.csv)中，B34 的 8362、7339、15391 上投影分支位移重标后对三单元完整交换 R=.588–.795，门分支 −.687 至 −.096，主剂量 16/16 过，更小剂量不稳定。阻断三行上投影变化后，三层全换的其余通路仍能复现显著响应。P4508 的 9998 白色结论未扩大。

**[选列和副作用](tests/gpt5/result/p4510/comparison/local/conclusion.json)。** 每层 128 列，静态对齐 B34 对三层全换 R=.249–.374。用其他科原卡片响应加权 .698–.787，简单写入能量 .709–.783，加权对能量 0/16 过。88 题两精度首选改变，三层全换、静态、加权、能量的双向首选复现分别 21、4、15、12。另 1,237 题两端相同，分别有 22、11、16、17 题出现额外改变。稳定花题 168 题两端首选无改变，不能验收编辑。

**[名称与问法](tests/gpt5/result/p4510/consistency/local/pairs.csv)。** spiny fiddlewood 果题原生两种问法都由红变蓝，表中学名 Citharexylum spinosum 两问黑色不变。果无真值，配对俗名有歧义风险。取两物种实际双头效应之差，换问法的一致性 C 在花、果为 .856、.865，换名称仅 .009、.001。21 对原花色全对组花题 .848、−.001。[只用天然差预报](tests/gpt5/result/p4510/prediction/local/pairs.csv)双头十色，同名称类型 R=.185–.238，首选命中 17/88，异名接近零，0/88。[全层扫描](tests/gpt5/result/p4510/profile/local/pairs.csv)物名均值跨名 C 从嵌入 .020 到观测最高 .088，末位最高花 .105、果 .077。四个位置没有一层达到跨名识别门，仅限制直接比较。

**复用与停做。** 以 tests/gpt5/p4510_ 为脚本前缀，field、matched、trace 用 check，scores、aliases、comparison、prediction、consistency、profile 用 verify，总核验运行 p4510_verify.py。audit.json SHA-256 24d98c0ac84bb04a88f72988c5d7bd2c236612d7b0af55252a846a878f682154。读取自然全层用 p4510_trace.load_trace(l)，先 bind()，六层复用 P4508，物名跨部位去重。field、matched 条件编号不同，各读自己的 offline_plan.json。下轮先分离供体与受体换名，按两问法两部位分别估计效应，优先复用自然读数和头输出。核对异名歧义及词元长度，用其他科学到的映射比较错配、词形和能量基线。停止重复静态搜列和末段整组搬运。未过跨名、部位和同色保护前不做权重编辑。独立新科、花果双参考、百万容量和同新色双向重载均未解决。

## 74. P4511　物名、花果部位与双头读取的分工（2026-12-19）

**20:05　GPT5。** [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7074) · [总入口](tests/gpt5/result/p4511/final.json) · [补充](tests/gpt5/result/p4511/complete.json) · [主清单](tests/gpt5/result/p4511/audit.json) · [逐题示例](tests/gpt5/result/p4511/examples.json)。按用户继续离线，本轮无中心查重、登记或归档。AGENTS 第 12、17、18 条未变。P4508 原题 Qwen3-14B，44 科 85 属 170 种 1,360 题，已见。三次 CUDA 串行，原生和尾段复用锚点最大误差 0，同机重算及 803 项独立核对通过。无权重编辑或独立盲测。

**[名称分离](tests/gpt5/result/p4511/effects/local/pairs.csv)。** 供体提供 B28/H6、B30/H5 的末位自然头输出，受体保留原题。取同一受体分别接收同属 A 和 B 的十色分数差。固定供体只换受体名称 C=.826–.867，固定受体只换供体名称 −.015–.013。共同中点等幅 8/8 过。错向控制也有两侧差异，不能单凭此认定颜色专属地址。原卡片 spiny fiddlewood 果题在俗名信号下两个受体都红→蓝，学名信号下分别红→红、黑→黑。果无真值。两端都换供体名称，原 88 道首选变化中 0 道在两精度复现两端。原 1,237 道首选不变中，同种异名信号引起 209 道两精度一致额外改变。[名录](tests/gpt5/result/p4511/names/local/cases.csv)有 candyleaf 重码，除去该对结论不变。

**[信号可迁移](tests/gpt5/result/p4511/map/local/pairs.csv)。** 用其他科原卡片拟合头输出差到颜色分数差的线性映射，学名训练俗名测试及反向 R=.201–.485，16/16 超过词形、长度、强度、错序。测试时已给对应名称的自然头读数。[从另一名称预报](tests/gpt5/result/p4511/aliases/local/pairs.csv) R=−.197 至 −.083，严格四向仅 2–4/85。共享读取不能代替同物寻址。

**[部位分离](tests/gpt5/result/p4511/factor/local/pairs.csv)。** 换名称的主效应在供体，换花果的主效应在接收题。固定供体部位只换接收题部位对完整调制 R=.795–.933。[条件预测](tests/gpt5/result/p4511/conditional/local/pairs.csv)利用 hs[27] 末位沿花果方向的位置混合两套线性映射。改写部位可判 678/680，交叉部位预报只过 12/16。[实际末位交换](tests/gpt5/result/p4511/transfer/local/pairs.csv)固定两头和供体，hs[23]→hs[24]→hs[25]→hs[26]→hs[27] 对完整花果调制的十色 R 依次 .005–.094、.016–.143、.121–.288、.456–.572、.574–.705。hs[27] 末位仅 6/16 同时胜互补和错向，保留前缀再读取。[方向](tests/gpt5/result/p4511/formation/local/pairs.csv)及[追加干预](tests/gpt5/result/p4511/basis_score/local/pairs.csv)以完整 hs[27] 交换为目标，改写单用原题方向 .573–.718，加入改写正交分量 .712–.874，8/8 过。但单用改写方向 .718–.871，未证明必须两维。两个问法均已参与估计。

**恢复与停做。** 总入口 SHA-256 c11d20b01266ceb3ae32adfa4a9405403378ade7d93b233df8aec94a1b4e248b。按研究记录运行 tests/gpt5/p4511_verify.py、verify_p4511_formation.py verify、verify_p4511_profile.py verify、verify_p4511_complete.py。三次干预条件编号不同，按各自 offline_plan.json 读取。优先查 B25、26 注意力和 MLP 写入与非末位再读取，固定双头供体，区分同幅错向、同色近邻和跨名。新问法、异名可靠性、新科花果双参考尚缺。停止直接用双头余弦认同物和重复末位交换，不提前编辑参数。

## 75. P4512　B25、B26 如何重读部位，同色近邻能否共享（2026-12-19）

**[总入口](tests/gpt5/result/p4512/final.json) · [分阶段核验](tests/gpt5/result/p4512/audit.json) · [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7125)。** 按用户连续离线指令无查重、登记、上传和归档，仅同机结果。AGENTS 第 12、17、18 条长期规则未改。沿用 P4511 Qwen3-14B 的 44 科、85 同属同花色对、双名称、两问法、花与果 1,360 道已暴露题。果无判分真值。两次串行 CUDA 241.50、247.63 秒，基准读数误差均 0。

**[单层](tests/gpt5/result/p4512/effects/local/pairs.csv)。** 固定两个后段供体头，以同属另一种与本种供体的十色分数差 D 为读出。E_l 只换成另一部位的 hs[l] 末位。前文仅部位词不同，逐层换部位词至末位前的 K/V 都能精确复现下一层 E。以 D(E下一层)−D(E本层) 为目标，B25 只换部位词 V、只换注意力写入分别过 16/16，单换 MLP 写入 0/16。B26 同顺序 5、8、0 格。B26 部位词 V 对 9998 增量 R=.525–.972，原生十色只有 .184–.277。精度路径差异需保留，不能由 9998 的响应反推存储。

**[选头](tests/gpt5/result/p4512/heads/local/cases.csv)及[连续两层干预](tests/gpt5/result/p4512/response/local/pairs.csv)。** 仅用其他科原题按 O 写入投影排序，B25 前五 15、16、32、33、34，B26 为 2、12、15、18 及 11 或 27。相对 D(E27)−D(E25)，每层一头、两头、五头分别过 0、3、16/16，五头 R=.668–.981，按原始幅度选五头也过 16/16。两个层都只换部位词 K/V 达 .737–.994，其他位置仅 .049–.277。其他科卡片平均头变化也过 16/16。E25 加五头对完整花果差异只有 .460–.668，不能拿局部结果代替全效应。

**[首选反例](tests/gpt5/result/p4512/limits/local/cases.csv)及[物种差异](tests/gpt5/result/p4512/specificity/local/pairs.csv)。** 5,440 个题与供体条件中，2,171 个 E25 与 E27 首选确实不同且两精度都确认。每层五头复现 1,811 个，部位词 V 复现 1,494 个，补 K 后 1,880 个（多 419、少 33）。ix=81/761 的 spiny fiddlewood 花题用本种花供体，E25 都白，E27 分别红、黄，五头只复现原题，K/V 两题都复现。上述是干预间复现，无真实改色结论。统一供体 B−A 后，两物种共有部分占 71.1%–84.6%，11/16 超 .75。五头对共有部分过 16/16，对接收物种差异 U 过 9/16。U 跨精度 C=.659–.777，学名对俗名 −.014 至 .043。这里供体和接收题同步换名，不能定位是哪一端失配。

**恢复与停做。** 总入口 SHA-256 ea25edc1c285c72ddc0878c01c1e1ea4695e8972f46199680cae5fb2a1b98a37。运行 tests/gpt5/p4512_audit.py、verify_p4512_specificity.py verify、verify_p4512_final.py，按 field、joint 两份 offline_plan.json 区分条件。保留 heads_failed_json 的序列化失败日志。停止重复换末位、按头数扫参和用共享响应指认同物地址。优先拆 q·k 和 softmax 分母竞争，保持 V 不变核对那 419/33 个已暴露条件。再冻结供体名称与接收名称独立交叉、第三问法，检验 U 能否由自然输入预测。异名、花果双参考和重载保护未过前不改参数。

## 76. P4513　部位词权重、供体与接收名称、第三问法（2026-12-19）

**[总入口](tests/gpt5/result/p4513/final.json) · [审计](tests/gpt5/result/p4513/audit.json) · [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7174)。** 用户连续离线指令，本轮无查重、登记、归档和上传。AGENTS 第 12、17、18 条长期规则未改。Qwen3-14B 原 44 科 85 同属同花色对，1,360 道旧题。第三种英文问法另用 64 道独立科试跑，验证 680 道，仍是原 170 个物种。格式门过，不代表果色有真值。

**[选择与竞争](tests/gpt5/result/p4513/effects/local/cases.csv)和[共同变化](tests/gpt5/result/p4513/common/local/pairs.csv)。** 以 E25 为起点，两层都只换部位词 V 的基础上补同词 K。每头固定当前查询，权重变化乘部位词的值为 F，其余词的总变化为 C，独立公式重建原生头增量相对误差 1.24%–1.38%。P4512 的 419 个新增命中中单加 F 复现 380 个，单加 C 20 个，B25/H32 单头 34 个，B26/H12 单头 32 个。旧题复现首选为 1,494→1,880/2,171，[新问法](tests/gpt5/result/p4513/test/local/conclusion.json)为 850→1,075/1,181。对同一接收题，补 K 后两物种供体共有的十色分数变化占平方能量 89.4%–99.8%，新题 93.1%–99.8%。F 对该共同分量过 16/16 和 8/8，对两供体之差只过 8/16 和 4/8，精度敏感。暂时改读与持久改色分开。

**[两端名称交叉](tests/gpt5/result/p4513/names/local/pairs.csv)。** 这里换回 P4512 两层总效应 T，即固定供体 B−A 的分差从 E25 到 E27 的变化。对两个接收物种平均为 S，作差为 U。固定供体换接收题名称，S 一致性旧 .599–.804，新 .669–.808，均过。只换供体名称后 S 均不过。U 只换接收名称时新题 −.022 至 .093，只换供体名称时 −.032 至 .053，新旧均无一格过门。同名跨问法 U 有 16/24 过门，同时翻转两端名称时 C 接近零。不能凭共享响应或单头位置认定同物地址。

**[自然回答基线](tests/gpt5/result/p4513/reliability/local/cases.csv)。** 全词表首选花色参考命中 603/1,020。两名称各三种问法六次全对 49/170，恒答白会有 72/170。六问全对数受色频和稳定性影响，禁止换算为容量。spiny fiddlewood 六次白，近邻 C. caudatum 的俗名 juniper berry 在后两问法答绿。按色均衡及参考歧义须另查。

**恢复与停做。** 总入口 SHA-256 54ab9375d5aa0baec33235e6394947d4cb4d691fa5bb3301a343a2f7061e7558。按记录复算 tests/gpt5/p4513_audit.py、verify_p4513_reliability.py verify、verify_p4513_final.py。failed_query 和 failed_rejoin 无成绩。两次有效 CUDA 241.53、209.31 秒，基准误差 0。[第三问法](tests/gpt5/result/p4513/wording/local/questions.json)前 64 条为试跑，hs0–hs40.npy 仅含后 680 条，三位置为物名末词元、部位词、末位。优先复用这些原场及 P4510、P4508 历史场，按科留出比较颜色频率、词形、同属同色与同物异名；再预测固定供体下的 U。第三问法不能复用为调参后的新盲测。停止重复扫头和单靠六问全对数估容量，未定位个体事实前不改权重。

## 77. P4514　跨名配对、花色分差与同属异色的复核（2026-12-19）

**[总审计](tests/gpt5/result/p4514/audit.json) · [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7227) · [复核入口](tests/gpt5/p4514_audit.py)。** 延续用户本次全离线指令，无中心查重、登记、上传和归档。对读 AGENTS 第 12、17、18 条，长期规则不变。Qwen3-14B，旧植物 340 种，两组各 85 对，重复问法不另算物种。未写权重。两次同机审计 SHA-256 9b01bef95ab45811ceb486cd07ca008465b79dfa40b8c6d2fa6b0f03e72d2edc。

**[同属同色跨名](tests/gpt5/result/p4514/match/local/pairs.csv)与[供体响应](tests/gpt5/result/p4514/predict/local/pairs.csv)。** 41 边界×5 位置或差值×2 度量，学名和俗名一一配对最高均值 71.37%，三元组 65.29%。0/410 满足全条件。三元组打平的 47 对无一候选过校正。原三问法六答全对的 17 对有 13 对白花。只换接收名称，共同分量 S 一致性 .834–.913，个体差 U 为 −.049 至 .083，按科留出、换接收名称的 31 个预测方案最高单格 R=.01164。不要重扫原层或把 S 当个体事实。[颜色读出](tests/gpt5/result/p4514/color/local/conclusion.json)在末位 hs[39] 对原生色组一致率已超 92%，真值、色组首选、全词表首选分别记账。蓝、红、棕各一属，按科留出会缺训练正例。

**[位置修复](tests/gpt5/result/p4514/right/local/index.json)。** P4477/78 旧左补齐，先部位后名称时，同一前缀的“花”在 hs[33] 随长度出现九种状态。within 停止。CUDA 144.53 秒，右补齐 64 列，3,400 题的 hs[0..40] 同前缀均逐位一致。新旧第一槽变 60 条，双方唯一首选的 3,201 条中变 3 条。严格颜色类别含并列/非色缺失共变 107 条。复用 right/local/questions.json、scores.npy 和 hs0.npy 至 hs40.npy。五段各 680 条，依次为 P4477 异色花、P4478 异色花、异色果、同色花、同色果。段内按属、物种、学名/俗名、先名/先部位，四列为物名末词、部位词、两者后首列、真实末位。果无统一真值。predict_failed、within_failed、within、paired_failed 均无成绩。

**[抵消固定色偏](tests/gpt5/result/p4514/controls/local/conclusion.json)及[迁移](tests/gpt5/result/p4514/corrected/local/conclusion.json)。** 只用于已知两候选色的相对排序。先在同科异属、每属两种同色取均值的 69 个比较（10 科）选中“花”位置 hs[33..40]，P4478 单问法右补齐复核学名/俗名 83.13/86.02%。冻结窗口转至另一批 59 科同属异色 85 对，先名后花只得 55.00%（48.21–62.46%），选层外 40 科 47 对 56.58%。末位同窗口 59.78% 仅属次要读出。两种问法、两种名称下，八层分差均值四格均正 23/85，全词表唯一首选对 172/680，四问全对 19/170 种，双物八问全对 0/85。Aegiphila integrifolia 参考白、A. elata 参考黄，第二问法学名均白、俗名均黄。[固定第一种及候选色后换属](tests/gpt5/result/p4514/paired/local/pairs.csv)，合并两库增量 +3.01 点（−11.19 至 +17.17）。不可从粗分数落差推定按属存储。

**恢复与下一步。** 同机运行 .venv/Scripts/python.exe -B -X utf8 -u tests/gpt5/p4514_audit.py。复算用对应阶段脚本加 verify，勿重跑 local。先核 P4476–78 参考来源、同物异名、同属异色例外和原生稳定性，复用 right 原场检验末位分差能否超过不含本物的色频、词形与近邻基线。P4497 已判明旧库新科双部位真值不足。双向正例不足先补独立来源。只在模型已会答、能预测个体增量的材料上追踪原生查询与内容通路，再做干预与同色双向保护。暂不加大 9998 剂量、不动参数，不把 23/85 当改色或容量。

## 78. P4515　同属花色例外、名称与问序（2026-12-19）

**[总审计](tests/gpt5/result/p4515/audit.json) · [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7280) · [复算入口](tests/gpt5/p4515_audit.py)。** 按本次用户指令全离线，未访问中心、查重、登记、上传或归档。AGENTS 第 12、17、18 条长期规则不变。Qwen3-14B，本机两次复算一致，SHA-256 2a29f996bfad164b180c559a1bca18df08341d95f913ddb7b7bc10776f479e2e。未写参数。两目标未闭合。

**[参考质量](tests/gpt5/result/p4515/references/local/cases.csv)与[逐物种答案](tests/gpt5/result/p4515/facts/local/cases.csv)。** P4476 原 5,653 种补回主色计数，1,205 种存在主色不超过半数的字段。多字段一致或至少一源 n≥10 且主色≥80%、其他计数来源均过半的并集 2,055 种，答对 4,529/8,220，四答全对 707 种。两条件均满足且俗名无竞争代码的严格组 208/419 全对，其中白黄 203。严格同色双过 37 属，异色双过 0/13 属。独立于测试物种的 3,497 个外部参考做同属/同科回退可中严格组 298 种，不能用高命中估容量。历史不同口径另见审计 historic。

**[属内置换](tests/gpt5/result/p4515/named/local/pairs.csv)与[跨名预测](tests/gpt5/result/p4515/residual/local/conclusion.json)。** 科名与属名只读 named/local/cases.csv，原 shuffle 这两列同名冲突已重建。109 个无俗名冲突的混色属共 616 种，属等权四问全对 19.62%，属内打乱标签期望 18.66%，增量区间 −0.55 至 +2.56 点。对属内中心化的 11 色分数差，用 hs[33..39] 末位预报，使用其余各科拟合的增益系数。只换问法 R=.8006，换名和问法 .0229。[逐属删除重拟合](tests/gpt5/result/p4515/influence/local/pairs.csv)发现 Cornus 占原净改善 44.22%，去掉四个双过属仅 .0086。R 仅为相对零预报的分数差误差改善。

**[十问逐题表](tests/gpt5/result/p4515/challenge/local/cases.csv)与[交叉复核](tests/gpt5/result/p4515/challenge/local/pairs.csv)。** 先部位/先物名，The answer is 或 The color is 接开引号。改变顺序和答案开头 R=.7757，再换名称 .0244，区间跨零。616 种四答全对 149，十答全对 95。双过属由 Allium、Cornus、Salvia、Solanum 减至 Cornus。C. controversa、C. drummondii 白，C. mas 黄，30/30。后者六字段一致但单个计数来源不足 10 条，严格组无异色双过。Linum 五个严格物种仅 12/50，蓝花 L. pratense 和黄花 L. trigynum 均十答蓝。

**原场和停做条件。** 先复用 [screen](tests/gpt5/p4515_screen.py) 的 load15 与 [order](tests/gpt5/p4515_order.py) 的 retrieve15，按 questions.json 补回 P4514 right 旧行和去掉重播锚点，禁止直接按文件行号拼接。两批右补齐四位置全层场约 18.23 GiB 含复核件。CUDA 成功轮 235.30、167.26 秒。order_failed 与 order_quote_failed 的短前缀首词门未过，仅有试跑，transfer_failed 和 facts_failed 无成绩。复算各脚本用 verify。下一步优先验证 Cornus 俗名词尾和来源混杂、独立直接花色与另一组无提示异名，加入多科可靠例外和 Linum 偏误对照，先预报个体差和同色邻居损伤。不得将一属解释为稳定通用地址。不重复采全场或给 9998 加量，未达到双向事实与预测门前不写参数。

## 79. P4516　换属名后的花色分差和单物种例外（2026-12-19）

**[审计](tests/gpt5/result/p4516/audit.json) · [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7335) · [复算脚本](tests/gpt5/p4516_audit.py)。** 本轮按用户指令离线，未查中心、登记、上传或归档。AGENTS 第 12、17、18 条未改。Qwen3-14B，本机两次总复核哈希 250272b0f7fca91c6634c2c9b369bf995d9507e096fc73cbc42ade82ade135b7，未改参数。2,624 条新输入、95 条旧题复用，16 条锚点不计样本。正式 GPU 含试跑 173.21 秒。不同读出批量有 7 个分数变化，最大 .00818，首选不变。原批量全场复算逐值一致。

**[异名来源](tests/gpt5/result/p4516/roster/local/cases.csv) · [逐名答案](tests/gpt5/result/p4516/behavior/local/cases.csv)。** 241 种 369 个异名，原十答全对 38，纳入异名仍全对 20。宽组只剩 Cornus 有同属异色双过，严格组零。Cornus 三种原 30 答加 4 异名 20 答共 50/50。单独 dogwood 五答白，Cornelian cherry dogwood 与 European Cornel 各五答黄，排除单凭词尾的解释。大小写对照不重复计分。补查六表仍未增加 C. mas 独立计数。Linum trigynum 的异名 Linum gallicum 仍五答蓝，补充记录为黄橙大类。Adenolinum pratense 四粉一无效。

**[改名预测](tests/gpt5/result/p4516/transfer/local/cases.csv) · [前缀对照](tests/gpt5/result/p4516/prefix/local/cases.csv)。** 保留种加词的 119 个异名、104 种、45 属、29 科。以新旧属名单独输入的 11 色中心化分差，预报完整学名改变后的分差。科外拟合一个系数，同问法 R=.8527/.8529，跨问法 .8019/.7405。仅旧属名加外科均值 .425/.420。读到属名末词元时提前读出 hs[20..27] 仅 .098–.107，hs[33..39] 为 .141–.153。另测个体增量，扣各自的属名效应，旧完整名分差对新名的预测未过四格及错配门。R 仅表示分数变化的相对误差改善。严格换属组仅 19 属。不能换算成知识正确率。

**[已开封的发现材料](tests/gpt5/result/p4516/matched/local/conclusion.json)。** 属名在 NP、PN 均有同一有效首选，按对应物种参考记分。两次均错、完整名五次全对的 7 种为 Allium ursinum、Clematis brachiata、Clematis florida、Clematis virginiana、Cornus mas、Ipomoea pandurata、Utricularia juncea。两次均对、完整名五次均有效且全错的 7 种为 Epilobium rigidum、Lonicera canadensis、Lonicera hirsuta、Lonicera reticulata、Papaver argemone、Solanum aethiopicum、Solanum pseudocapsicum。后组错色不要求相同。另有 129 种两端均错。两组颜色和属分布不均，勿直接按组均值判定机制。

**复用与停做。** 通过 [layout16 与 join16](tests/gpt5/p4516_data.py) 还原完整索引，核对 layers/local/conclusion.json 的 order 再读 layers/local/scores.npy，形状 41×8789×4×11，按原批量 768 读出。位置依次为物名末、花、二者之后一列、末列。先查 [逐层表](tests/gpt5/result/p4516/layers/local/cases.csv) 和 [同属切换配对](tests/gpt5/result/p4516/matched/local/pairs.csv)。复算用阶段脚本 verify，不重跑 local。下一步在同属、参考色、长度与属名偏向可比的条件下，区分共同偏向与个体纠正，验异名同向及同色近邻损伤预测。另供不同科的可靠新例外才可确认。未过门不重采全场、不加量 9998、不改权重。

## 80. P4517　完整学名的纠正、B34/9998 与 7339（2026-12-19）

**[审计](tests/gpt5/result/p4517/audit.json) · [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7388) · [核验入口](tests/gpt5/p4517_audit.py)。** 仅本轮按连续用户指令离线，未访问中心、查重、登记、上传或归档。AGENTS 长期规则未改。Qwen3-14B，单机两次复核 SHA-256 f2d40fda14f26b3778a6ed2b1591863c93014436e0323200d4e2a49580641b8d。3956 条旧输入补采缺失的原生头和乘积，GPU 203.19 秒，41 边界与旧场一致，未干预、未改权重。没有新增独立物种。

**[匹配](tests/gpt5/result/p4517/matched/local/cases.csv)与[分层预测](tests/gpt5/result/p4517/scores/local/pairs.csv)。** 第 79 节 7 个纠正案例仅 5 属，白 5 黄 2，3 种严格。与 129 个持续错样本按属、参考色、词元数精确匹配 0，容许差一词元仅 Allium ursinum 配 A. triquetrum。反向 7 种无严格种，只有 1 个目标精确匹配。不可当成有力的因果对照。全 616 种，从另一问法提前读取，学名减属名的 11 色分差 R 在末位 hs[20..27]、[28..32]、[33..39] 为 .019、.410、.621。换成预测多词俗名减末词，后窗 .050。按科留出，旧样本内部评估。

**[分差分解](tests/gpt5/result/p4517/account/local/cases.csv) · [单元](tests/gpt5/result/p4517/units/local/cases.csv) · [权重行与上游分段](tests/gpt5/result/p4517/trace/local/cases.csv)。** Cornus→Cornus mas 黄减白增量 NP +16.12、PN +18.43。B34/9998 直接项 +4.82、+4.55，7339 为 +5.58、+6.99。前者主要改变白色竞争，后者主要改变黄色竞争。上投影的最大单项在前者是 B33 MLP，后者是 B28 或 B29 注意力。它们是自然端点的分数分解，含最终归一化、词元组积分及单列余差，不能当作因果删除效果。学名全部分量数值余差平均绝对值 .03677。9998 的跨问法校准 R=.128/.089，未过两向门。

**[提前预测](tests/gpt5/result/p4517/early/local/pairs.csv)和[增量检验](tests/gpt5/result/p4517/added/local/cases.csv)。** 56 次按科留出全选到 7339，旧材料上事后追加两列。用真实权重行提前读 hs[28..32]，不看最终输出，9998+7339 单独 .246，完整读出 .410，合并 .451。增量 .0413 [.0156,.0722]，不及 .05。比加 8362+15391 的增量区间跨零，改俗名仅 +.00495。不可把 R 当作答对率、容量或编辑概率。

**恢复和停做。** 复用 [native](tests/gpt5/p4517_native.py) local/questions.json 的 j 对回 P4516。b0…b39.npz 的 head 是 o_proj 前拼接头，mid 为注意力相加后状态，z 为下投影前乘积，均按 BF16 位保存。trace/local/projection.npz 按 hs0、mid0、hs1…mid34 排列。脚本用 verify，勿重跑 local。先利用这些记录拆 B28–30 各头与 B31–33 各列投向 B34 两行的份额，固定错配、旧列与不含白黄的对照，检查跨名同向及同色近邻损伤预测。补不同科的独立匹配例外、同物不同部位与同色双向事实后再评估原模型干预和编辑。暂不重采、不加量、不写参数。

## 81. P4518　同色花的跨名配对、单名检索和两行输入（2026-12-19）

**[总审计](tests/gpt5/result/p4518/audit.json) · [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7441) · [核验](tests/gpt5/p4518_audit.py)。** 本轮按用户连续指令离线，未查中心、登记、上传或归档。AGENTS 第 12、17、18 条长期规则未改。仅 CPU 复用 P4517 本地 Qwen3-14B 旧题 3956 条和实际权重，不改模型。18 科 163 种选来源，另 38 科 453 种评估，均已暴露。7 阶段 verify 和两次同机总复核一致，SHA-256 0b8cf26ab590b0c023dbacb7823b979921c03ba1abaee53daddc7aa10e44bec2。route 保存字段重名失败，保留失败索引。用 route_fixed，只修了输出目录及字段。现有阶段只运行 verify。

**[原生来源](tests/gpt5/result/p4518/sources/local/pairs.csv)与[跨名预报](tests/gpt5/result/p4518/contrast/local/cases.csv)。** 按两行上投影筛出 B29/H14、H10 与 B31–33 各 128 列。Cornus mas 在发现组，H14 两问法均为投向 9998、7339 的最大绝对单头。学名减属名，跨问法两行联合 R=.591，能量对照 .613，换多词俗名减末词 .037。[完整读出增量](tests/gpt5/result/p4518/forecast/local/cases.csv)仅 .0106，未过 .05。事后用同一批 1966 个同属物种对直接比完整 A−B，不扣参照词。学名内 .737，俗名内 .732，学名到俗名 .0095。直接用最终 11 色分差跨名也仅 .0284。R 为相对平方误差改善。

**[配对](tests/gpt5/result/p4518/route_fixed/local/pairs.csv)、[单名检索](tests/gpt5/result/p4518/route_fixed/local/cases.csv)与[二维对照](tests/gpt5/result/p4518/controls/local/pairs.csv)。** 在同属同色、俗名同尾且学名与俗名无共同词元的 799 对上，双头 256 维跨名配对 .841，字符 .674，hs[27] 末位 .776。独取直达 B34/9998、7339 上投影的二维平面 .407，正交部分 .833。1024 组其他真实上投影行中位 .571。全 1293 对或字符打平 278 对，与二维对照的差异区间跨零。均为探索。单给学名，在同属俗名内检索 .388，随机 .261。两种黄花毛茛 R. abortivus 与 R. repens 各十答全对、双头配对正确，属内 16 选 1 两种问法都错取 rock buttercup。此例位于 identity 和 neighbors 的 panel.npz 第 1083 行（从零计）。

**[同色保护](tests/gpt5/result/p4518/neighbors/local/pairs.csv)及恢复。** 固定输入，学名减属名作键，在另一问法下要求学名与俗名均能选 A 保 B、选 B 保 A，目标 ≥.5，邻居绝对响应 ≤.1。两头加 384 列、双头单独均为 0/1293，稳定全对仅 114 对 12 属，双严格仅 22 对 3 属。仅局部重叠，未做编辑。sources/local/panel.npz 保留索引和各路直达项，route_fixed 的 basisQ、effective 顺序 H14 再 H10。下一步先在原场对照单名检索的词形、静态嵌入及未知候选属，按异名和科分层，再分解 B29 双头实际读取的物名、部位、前缀，检验正交部分经 B30–33 的间接作用。优先补跨科可靠双部位与同色事实。暂不重采整场、不加 9998 剂量、不写权重。

## 82. P4519　物名内容、共享传递和单个物种选择（2026-12-19）

**[审计](tests/gpt5/result/p4519/audit.json) · [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7484) · [核验](tests/gpt5/p4519_audit.py)。** 本轮按用户连续指令离线，未访问中心、查重、登记、上传或归档，长期规则不变。Qwen3-14B，18 科 163 种发现，38 科 453 种评估，均为旧数据。只补缺失的 Q/K/V，CUDA 两段 197.35、53.69 秒。3956 个输入四处 hs[0..35]、B29–34 末位各头均与 P4517 逐位一致。十阶段 verify、两次同机总核验通过，哈希 44f6546fb2c16b605b49bd30d5394b0b54903947dac3de9f58a39f4de2221654。transfer 逐行分母索引失败，用 transfer_fixed。原件已保留，勿重跑 local。

**[分解](tests/gpt5/result/p4519/attention/local/pairs.csv)和[共享传递](tests/gpt5/result/p4519/shared/local/cases.csv)。** 719 对同属等长学名，H14/H10 的输出差中物名位置有符号份额 .977–.990，V 项 .704–.807。花部位固定。原始注意力质量、差异份额和参数存储量分开。P4518 直达正交方向经后续计算也会影响 B34 局部导数，学名 9998/7339 的正交梯度平方份额 .257/.205。[跨问法](tests/gpt5/result/p4519/transfer_fixed/local/pairs.csv) 2110 对学名的两行差 R，直达 .633、逐物种导数 .691、同属错配 .702、发现组单矩阵 .695，学名到俗名完整 .005。不能升级为因果编辑或个体特有算子。

**[单名检索](tests/gpt5/result/p4519/lookup/local/pairs.csv)、[物名 V](tests/gpt5/result/p4519/readers/local/pairs.csv)及[组合](tests/gpt5/result/p4519/combine/local/pairs.csv)。** 不给属名，453 选 1 学名找俗名，双头 .192，字符 .138，hs[27] .251，等权物名 V .136。已知属名时 V .518，双头 .388。hs[27] 与 V 余弦等权 .289，反向 .343，替代学名 .139。双向两问序均找对 97 种，1293 对同色中两株都找对 77 对，稳定 17/114，严格 1/22。此为事后外部检索，不等于内部选择。

**[局部保护](tests/gpt5/result/p4519/guard/local/cases.csv)和[阈值上限](tests/gpt5/result/p4519/scale/local/cases.csv)。** R. parviflorus 与 R. repens 均能配对，最弱目标 .368/.403，彼此最大绝对响应 .697。组合键固定目标 ≥.5、邻居绝对值 ≤.1，0/1293。与其他 452 种的两种名称比，即使允许事后分物种定一个门槛，仍为 0/453。分学名与俗名独立设门槛上限 69/453、30/1293、严格 0/22。此为诊断，无权重写入、无重载或其他任务。

**恢复入口。** 复用 [capture](tests/gpt5/p4519_capture.py) 的 local/gqa.npz，行序同 P4517 questions.json，Q 对应 H10–14，K/V 共享，按 last 含末位裁切。B30–34 键值按 primary.npy 对齐，局部导数用 [jacobian](tests/gpt5/p4519_jacobian.py) 的 partial.npz，头顺序 H14、H10。下一步先在旧场物名末位分解 B29 V，核算属名、种加词、词形及上下文差异，先做异名和同色近邻留科预测并补跨科可靠双部位材料。停止重复头排名和简单阈值扫描，暂不加 9998 剂量、不写参数。

## 83. P4520　花色读取的物名来源、异名映射与同色保护（2026-12-19）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7529) · [主审计](tests/gpt5/result/p4520/audit.json) · [补充核验](tests/gpt5/result/p4520/forecast/local/index.json)。** 按用户指令延续离线例外，未访问中心、查重、登记、上传或归档。AGENTS 规则不变。Qwen3-14B，沿用 18 科 163 种发现、38 科 453 种评估，均为旧材料。主十阶段 verify 和两次同机核验通过，SHA-256 28b8d75f9721f3d9791904198902ac3c56f40f6a3b36f3fb1a2ca49f278f90e0。mapping 的旧对照口径有误、units 数组重名，均保留失败索引，改用 mapping_fixed 和 units_fixed。主核验按落盘 FP32 均值复算。其后 [p4520forecast.py](tests/gpt5/p4520forecast.py) 单独引用审计，verify 通过，索引 ffea869bfe583c19c9ca8afabce40b257c6edbf6a5087c48e2733151dcdeed34。勿重跑 local。

**[物名位置](tests/gpt5/result/p4520/end/local/cases.csv)、[残差分解](tests/gpt5/result/p4520/account/local/cases.csv)与[单元](tests/gpt5/result/p4520/units_fixed/local/pairs.csv)。** 同属等长学名 719 对，H14/H10 按实际平均注意力加权的物名 V 差异，名末占 .585–.750，低于 .90。共享属名前缀 ΔV 为零，QK 仍能改变。补缺失前缀与 B27 乘积的两段 CUDA 各 168.61、64.04 秒。全名 V 重建相对误差 .00267。MLP 净份额 .837–.851，嵌入直接项 .00019–.00033，未计其间接影响。事后最大单项 B27 MLP .107–.127。按发现组筛选的 128 单元占物名 V 差异 .055–.067，约为 B27 MLP 净项的 52%–53%。排名第一 B27/265 占 .042%–.057%。均为有符号分解。

**[跨名检索](tests/gpt5/result/p4520/mapping_fixed/local/pairs.csv)与[局部保护](tests/gpt5/result/p4520/guard/local/pairs.csv)。** 453 选 1 学名找俗名，整名 hs[12] 在六处事后最高 .306，较旧组合 .289 的差值区间含零。整名 hs[29] 残差映射 .245、错配 .231，末词元 V .036。hs[12] 双向两问序均对 118 种，追加全部替代学名仅 8/164。同色两株均找对 107/1293，稳定 10/114、双严格 0/22。R. repens 在 hs[12] 两次命中，R. parviflorus 一次误取 smallflower dwarf-flax。旧组合能配对两株但最低目标 .368/.403，邻居 .697。九种方法按目标 ≥.5、邻居绝对值 ≤.1 皆 0/1293。无实际编辑。

**[花色分差](tests/gpt5/result/p4520/color/local/cases.csv)、[词尾控制](tests/gpt5/result/p4520/suffix/local/pairs.csv)与[补充分解](tests/gpt5/result/p4520/forecast/local/pairs.csv)。** 2110 对同属，固定发现组岭回归，B29 名末 V 预测另一问序的 11 组模型得分差，学名/俗名同名 R=.180/.140，跨名 −.014/−.010。匹配末词元 ID 和长度，同名 72/586 对 R=.128/.102，跨名仍不稳。异色 817 对的预测方向与参考一致仅 .525/.537。固定外部读出后，B27 前 128 单元分得的误差降幅 .00437/.00188，对照静态选列 .00415/.00102，差值区间都含零。不能把物名高贡献当作颜色选择性、必要性或干预效果。

**恢复入口。** 按 P4517 questions.json 行序，end/local/panel.npz 的 addr 将各物名位置映射到 13000 个前缀。前 3956 行由 [old20](tests/gpt5/p4520_base.py) 复用，后 9044 行为 prefix/local/hs0 至 hs29。用 [raw20](tests/gpt5/p4520_features.py) 合并。block/local/z.npy 为原生乘积，connection.npz 的 coeff 对应 B27 down 到 B29 V。保留 4.12 GiB。下一步利用同物异名分开共同花色分差与名称偏差，按跨名有效分差选取部位已可见处的原生路径。加入同属错配、词形、投影范数和真实参考对照，预留新科再验。先补可靠跨科双部位与同色双严格材料，当前双严格仅 22 对 3 属。若共同项不胜错配，优先修正材料与读出。停止凭同批物名差异排名和调阈值，暂不加 B34/9998 剂量、不动权重。百万容量及双向持久改写均待证。

## 84. P4521　换名字后的花色信号与同色选择的反例（2026-12-19）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7608) · [总核验](tests/gpt5/result/p4521/audit.json) · [核验代码](tests/gpt5/p4521_audit.py)。** 本次用户要求继续离线。未访问中心、查重、登记、上传或归档，AGENTS 长期规则不变。Qwen3-14B，12 阶段 verify、两次本机总核验通过，SHA-256 8075337841c636b52d5bfca442002a5560a7363ab54424cf150ca15596ae509b。select 初次缺常量，在建目录前修复。总核验按科属与原始行序的差异已按物种索引核实。原件保留约 659 MiB。勿重跑 local。

**[换名与换问法](tests/gpt5/result/p4521/views/local/pairs.csv)、[真实参考](tests/gpt5/result/p4521/reference/local/pairs.csv)和[替代学名](tests/gpt5/result/p4521/alias/local/pairs.csv)。** 沿用 163 种发现、453 种评估。2110 对同属，五问法异序内积除以分差平均平方，同名 .9282，异名 .1481，4096 次属内打乱无一次达到真实跨名值。817 对异色方向十次都对 142、十次全反 108，双株全答对 0。按属平均方向正确 .556，区间跨 .5。以其他四问预测第五问，学名到俗名 R=.0289，反向 .0068，均跨零。双名到替代学名均值 .0322。[词形](tests/gpt5/result/p4521/spelling/local/pairs.csv)中两株同时换到同一新属有较好分差预测，仅 17 属。[原生读出](tests/gpt5/result/p4521/predict/local/pairs.csv)查 z9998Raw，同名 R=.099/.107，异名 .002/−.011。未新增 9998 因果证据。

**[附加参考](tests/gpt5/result/p4521/materials/local/cases.csv)和[增补名册](tests/gpt5/result/p4521/roster/local/pairs.csv)。** P4476 的 5653 种精确对齐 6 份旧表，新增果色候选 56，原有 9 项退出。花果各两表且异色、俗名无竞争的 4 种，无同属同花色对，成熟与独立性未核实。R. repens 新表 yellow_orange 只按复杂值处理。P4515 原严格口径保持，新筛选下原双严格 22 对收缩为 17 对 3 属。回到原 2055 种四问筛选，64 种额外物种符合补问门，旧 25 种分开计数。

**[CUDA 采集](tests/gpt5/result/p4521/capture/local/index.json)、[逐题与配对](tests/gpt5/result/p4521/coverage/local/neighbors.csv)、[检索](tests/gpt5/result/p4521/neighbor/local/pairs.csv)。** 补 382 条、复用 2 条、校验 16 条。三对新增问法与旧结果合并后，新增组后六答 365/384，52/64 种十答全对，48/64 对双方十答都对，白 25、黄 22、蓝 1，19 属 10 科，未达 20 属。合并旧组共 68/106 对，不改变新增组判决。hs[27] 末位置在 64 对上同色配对 .7845，单名 64 选 1 按配对端点与属加权 .4343。仅 Senna covesii 和 S. siamea 这一对在全部组合单名检索双过。不能据四答全对预筛后的命中估计知识容量。

**[局部保护](tests/gpt5/result/p4521/select/local/cases.csv)。** 旧两问学名或双名训练外部最小范数读出，新三问双名双向，目标最低 ≥.5、非目标最大绝对值 ≤.1。新增 48 对中双名 hs[27] 邻株过 0，hs[34] 过 1，扩大保护后均为 0。白花 Stellaria alsine / S. nitens 在 hs[34] 目标最低 .725/.579，相互 .09783/.06917，训练外最大绝对值 .58845/.44027，分别为 Muhlenbergia frondosa / Drosera aliciae。QR 独立解的差小于 1.23×10⁻¹¹。只是外部选择反例，无原模型改色。

**恢复入口。** 用 [stack21](tests/gpt5/p4521_coverage.py) 合回旧四问。capture/local/questions.json 的 384 行按每个物种三问法、每问学名后俗名，old≥0 用 P4514 right，另 382 行由 new.json 顺序指回。保留 41 处四位置 BF16；coverage 的索引包含旧 25 种，不能当成 select 的 64 行。select/local/panel.npz 按新增 64 种加 test 指定的 453 种排列保护输入，27_dual / 34_dual 轴为选择对象、接收物种、新问法和名称。下一步固定繁缕与上述最大干扰物为探索反例，检查跨名目标响应和外溢在部位可见后沿原生读写路径的共同来源，先在新科与独立异名预测最坏外溢，预留未见保护集。补非白黄、异色双方可答及成熟果实独立来源。停止同批调阈和 9998 加量，未过关前不写权重。

## 85. P4522　嵌入、读取与跨名称保护的证据复核（2026-12-20）

**[GPT5 方案和文献](research/gpt5/docs/AGI_GPT5_MEMO.md#L7682)。** 本轮复核已有记录与公开论文，无新增实验、干预、中心操作或归档。AGENTS 第 17、18 条不变。上轮实测与恢复入口仍在第 84 节。两条目标均未解决。

**沿用正确口径。** [20 对译词](tests/glm5_temp/noun_embedding_atlas.py#L205)均胜各自异类均值，[.1902 与 .0294](tests/glm5/result/multiplex_dimensions_v1/multiplex_summary.json)为 Qwen 静态嵌入的组内余弦，跨组 .0193。GLM4 给色网格的主效应合计 69.91%，颜色约 10.4%，纯加性残差 30.09%，见 [P4421](research/glm5/docs/AGI_GLM5_MEMO.md#L44023)。[P4469](research/gpt5/docs/AGI_GPT5_MEMO.md#L3355) 的 .922 和 .086 是换 V、K 后对全交换效应的投影。9998 参与部分颜色竞争。[P4470](research/gpt5/docs/AGI_GPT5_MEMO.md#L3474) 的 hs[8]/hs[12] 为指定读法的跨组差异。[P4505](research/gpt5/docs/AGI_GPT5_MEMO.md#L6776) 双差 .991/.993 是已知单段干预后合成联合干预的相对误差得分。不能用上述结果推出统一解压层、独立颜色旋钮、全局加法绑定或百万容量。

**下一阶段先预测异名和最坏干扰。** 冻结[繁缕和两种外溢对象](tests/gpt5/result/p4521/select/local/cases.csv#L362)为已暴露反例。先复用 P4521 和 P4519–20，CPU 比较词形、属均值、整名表示、名末读值、部位可见后的加法与乘积。预留未见科、异名及未参与选取的保护集。按科估算功效后再冻结跨名预测增益，另核实真实花色方向。分开预测全位置输入命中与下游分差敏感性，检验哪个物种最先失守。P4465 的单列干预只作基线。外部响应超线不等于真实编辑损伤。缺少成熟果色独立来源，不能用这两种繁缕演示花果双部位成功。未过异名、参考、保护与原模型因果门前不做持久写入，暂停同批调阈与 9998 加量。

## 86. P4523　跨名称预测、外部误触与物名对照（2026-12-20）

**[研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7723) · [总核验](tests/gpt5/result/p4523/audit.json) · [入口](tests/gpt5/p4523_audit.py)。** 本轮延续用户离线安排，未访问中心或归档。六阶段 CPU local、verify 通过，两次本机总核验一致，SHA-256 822cfd4f75b2945e0f186bfae81e8248d731387bba95f8578cc7903cffb9939b。discovery 和 alias 是保留的首次失败，成功目录为 development、forecast、risk、address、boundary、alias_fixed。仅复用 Qwen3-14B，未干预、未编辑、无新盲测。AGENTS 第 17、18 条不变。

**[跨名花色](tests/gpt5/result/p4523/forecast/local/pairs.csv)。** 163 种留发现科选方法，453 种 77 属 38 科评估。用源名称 1、4 两问预测另一名称 0、2、3 三问。学名→俗名的整名 hs[12] 与 B29 双头乘积核 R=.0016，俗名→学名的 B34 门和上投影交互 −.0248，真实方向 .493/.503，均未过门。B34 全乘积同名预测 .543/.612，异名 .010/−.093。不能据此认定无共同知识。

**[预警](tests/gpt5/result/p4523/risk/local/pairs.csv)与[保护](tests/gpt5/result/p4523/address/local/pairs.csv)。** 预报原外部读出的最坏干扰，hs[34] 问法均值偏移校正将误差 .0804 降至 .0481，前十 61→63/64，首位仍 36/64，仍漏 1092 个超线组合。加入 163 种背景的 652 条零响应约束，配对局部过 1→4/48，广保护仍 0。未测原模型损伤。

**[位置](tests/gpt5/result/p4523/boundary/local/pairs.csv)与[留名对照](tests/gpt5/result/p4523/alias_fixed/local/pairs.csv)。** 探索性双名读出。hs[12] 名末同一选择器的最弱目标都高于其他物种最高有符号响应，64/64 可排序，答案前 hs[34] 仅 18/64。另一指标是同一道题在 64 个选择器中排名，单名训练后同名换序 64/64、异名仅 3/64，两方向相同。第三学名全问排首 84/242，拼写 103/242。最终双名名末与答题分数乘积在 517 种上 17/48 对双过，扩至 2055 种为 0/48。补齐 163 种其他问法后单向仅 5/64 通过，含 S. alsine。S. nitens 对 Moenchia erecta 最大外溢 .532。复核以 audit.extended 为准，alias_fixed 单名列只作换序识别。

**恢复入口。** 使用 p4523_discovery.py verify 等六脚本及 p4523_audit.py。按 development 的 train/test 与 forecast 的 pairs、boundary 的 order、alias_fixed 的 owner/sel 对齐。不得把同一前缀的两问当独立重复。冻结五个单向正例及 S. nitens 失败，区分末词元、名称重叠和真正跨名身份。优先补无共享词元的可靠异名、独立科属、非白黄和成熟果色。未胜拼写及未通过广保护前，停止同批调阈、同类加法扩展、9998 加量和权重编辑。

## 87. P4524　换名后答对花色与选中个体分开检验（2026-12-20）

**[研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7762) · [总核验](tests/gpt5/result/p4524/audit.json) · [核验脚本](tests/gpt5/p4524_audit.py)。** 按用户要求离线、跳过中心查重与归档。Qwen3-14B 4e0e90ad，八阶段 local、verify 完成，两次同机总核验 SHA-256 eb5bf7f23e1a05ca3f9c41acbe34af26d11e1645aff3dbee9e15df69f31d7316。spill、spill_checked 为前两次数组维度错误，已留索引，成功目录为 interference。保留约 1.59 GiB。AGENTS 第 17、18 条不变，无权重修改或原模型干预。

**[名册](tests/gpt5/result/p4524/roster/local/cases.csv)与[采集](tests/gpt5/result/p4524/capture/local/index.json)。** 2055 种扣除原 616 种后，复用本地 USDA、NCSU 存档。每种选一个新历史异名，480 种 360 属 89 科，NP/PN 模板 1、4 共 960 条，保存 41 处四位置原生值，16 条锚通过。仅材料新，不算新物种盲测。capture/local/questions.json 按两题一组，extension/local/panel.npz 的 owner 映射原 2055 种。读旧结果用 verify，勿重跑 local。

**[身份](tests/gpt5/result/p4524/identity/local/pairs.csv)、[检索](tests/gpt5/result/p4524/extension/local/pairs.csv)与[花色](tests/gpt5/result/p4524/joint/local/conclusion.json)。** 原 64 种换名识别 hs[12] 两向各 3，改 hs[34] 答案前中心化余弦为 21 和 19，随读法和位置变。新名 2055 选一，两问都唯一排首，hs[12] 128/480，字符拼写 164。末词元相同 114/148，种加词也相同 111/139。无共享词元 0/77，仍有 34 种两问花色正确。新科 26/90 对拼写 46。新 480 两问花色正确 216，固定黄 222，科内多色子集 169 对置换期望 140.30，但 268 个同属对无一异色。

**[固定双路乘积](tests/gpt5/result/p4524/interference/local/cases.csv)。** 保留最低 .50 和最大非目标绝对值 .10。旧五例只加新非目标后剩四，Coffea arabica 在 C. excelsa 超线 .1454。有自身新异名的三例仅 Senna covesii 过，仍共享 covesii。原 64 种可补自身 27 种，单过 1/27，双方都有新名者双过 0/10，所有可用条件 0/48。S. nitens 换成 Stellaria praecox 两问仍白，选择仅 .0212/.0128。S. alsine 换成 Alsine uliginosa 两问 hs[34] 都排第一，实际首词元 purple 和 v，后者未分类。编辑效果仍未测。

**[同色](tests/gpt5/result/p4524/matched/local/pairs.csv)与[异色](tests/gpt5/result/p4524/mixed/local/pairs.csv)。** 事后旧档复算。同属同色两株各四答都对 1532 对，答案前 hs[34] 跨名两正确边都压过两错配边仅 110 对，拼写 280。复用 P4516 旧评估中 164 种第三学名，同属异色 123 对仅一对酢浆草异名两问双方都中，原名、俗名、异名合并全中 0 对。34 个含不同花色的属共 116 种中异名两答都对 29，属内置换期望 25.22，p=.083。无共享词元异色对仅 2。不得同新 480 合并计算或称盲测。

**恢复入口。** 用 p4524_audit.py 核对源，按 mixed/local/panel.npz 的 owner 与 pairs 回查旧档。下一阶段先补跨科分离、无词元共享、非白黄及成熟果色独立参考。用同属异色确认多名多问能否稳定区分个体，用同属同色检验目标与最坏误选，再按未见科预测真实分差和外溢。两名字给定后的相对配对不能直接充当独立选择。未过行为、拼写及大范围保护前，停止同批调阈、B34/9998 加量及参数写入，不把首词元命中当完整生成或容量。

## 88. P4525　同属异色花色检验与统一调分上限（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7811) · [总核验](tests/gpt5/result/p4525/audit.json) · [脚本](tests/gpt5/p4525_audit.py)。** 按用户安排离线，未连接中心、查重或归档。八阶段 local、verify 及两次本机总核验通过，SHA-256 f2d1b963631d07f30097c5db7a4cc335042b4e3daa3fb62fc1b37c0fb6987917。contrast 首次在导入阶段失败，没有开启分析，修复后正常。无模型干预或编辑，AGENTS 第 17、18 条不变。

**[名册](tests/gpt5/result/p4525/roster/local/cases.csv)和[采集](tests/gpt5/result/p4525/capture/local/index.json)。** 本地 USDA 同编号双名，KO、NHM、NCSU 和六份 AusTraits 档案精确物种名对齐，3,244 种双名候选中 1,501 种进入扩展参考，所有属内异色者入选。583 种 118 属 51 科，Qwen3-14B 4e0e90ad。2332 条无提示花色题，依次学名 NP、PN、另一名 NP、PN，固定末句模板 2、4。41 处四位置 BF16 与 16 锚。原件约 3.71 GiB，勿重跑 local。异名与花色参考有来源局限，未证明成熟果色。新材料与旧 163 种按科分开统计。

**[行为](tests/gpt5/result/p4525/behavior/local/pairs.csv)与[差值](tests/gpt5/result/p4525/contrast/local/pairs.csv)。** 首词元四问均中 93/583，属内置换期望 90.52。较强且有异色对照的物种 17/87 对 12.04，剔除虎耳草科仍 15/85 对 11.03，较强且换名不共享词元者仅 3/26。1,316 对同属异色中四次分差同正 320，对属等权 22.28% 对置换 22.69%，未过门。双方八答全中仅 Saxifraga aizoides 与 S. sibirica，均有共享词元，异色双无重叠 0/573。S. aleutica 四答白，紫色参考仅一条 NHM。冻结案例只供探索。

**[加分可行区间](tests/gpt5/result/p4525/offset/local/pairs.csv)与[11 色上限](tests/gpt5/result/p4525/ceiling/local/pairs.csv)。** 只比较两种参考色，允许逐对单独挑一档偏置，四格区间相交仅 28 对。面对全部 11 个颜色组，全批共用一套每色固定偏置，最多 7 对八问都胜。保护原分组四问均胜的 102 种或逐题保护原有 854 问时，最多 1 对，与原先一致。整数差分约束和独立兼容图最大团上界一致，留有达到上限的向量。分组胜出与全词表唯一首词元分开，不外推到个体条件化编辑。

**[跨名](tests/gpt5/result/p4525/identity/local/pairs.csv)与[非目标](tests/gpt5/result/p4525/guard/local/cases.csv)。** 对两名称库做前十相似度校正，hs[34] 答案前双向两种问序唯一首位 36→62/583，字符 94→126。无共享者 33 对 23/376，差值区间跨零。同色两株八答全对 183 对，校正后答案前全库双过仅白花 Cornus asperifolia 与 C. racemosa。旧 64 个双路读出在新 583 种上超线 79/37,312。Erysimum ammophilum 在 Eriogonum ammophilum 误响应 .21629，P4524 两个剩余候选只保留 Senna covesii，仍有拼写混杂。

**恢复入口。** p4525_capture.members25 对齐 capture/local/questions.json 每四行，behavior/local/panel.npz 含全部同属对，contrast/local/panel.npz 仅异色，ceiling/local/panel.npz 的 active 映射异色对，guard 的 64 行沿用 P4523。先从已存原场预测同属基线之外跨名可复现的个体分差和最大误触。按科分开发现与留出，补双名无词元重叠、非白黄、多来源和成熟果色参考。未过行为、独立识别及保护前不做 B34/9998 加量、权重写入及同批阈值搜索。

## 89. P4526　同属花色分差的跨名预测与误选上限（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7874) · [总核验](tests/gpt5/result/p4526/audit.json) · [脚本](tests/gpt5/p4526_audit.py)。** 按用户安排离线，无中心请求或归档。复用 P4525 的 Qwen3-14B 原场。七阶段 local、verify 和两次本机总核验，SHA-256 07e191e668789d55becdaa7843241bf5e7336075b5ebbdc4a000d113a5712fa0。无新盲测、GPU 前向、因果干预或权重修改。AGENTS 第 17、18 条保持不变。

**[分差](tests/gpt5/result/p4526/profile/local/pairs.csv)与[读出](tests/gpt5/result/p4526/trace/local/cases.csv)。** P4525 已见 583 种中按科分 155 种开发，428 种 41 科 1,765 同属对评估。11 色组分数先减每题均值，再取同属两株差。属等权，同名换问序内积一致性 0.931，换名换序 0.093，置换 p=0.0049，未过 0.10。仅两名不共享词元且另一名为俗名的 757 对为 0.897 和 −0.002。四格平均保留能量 52.98%，跨名无关时同名重复已给出 48.27%，不能将前者解释为存储比例。hs[27] 至 hs[35] 的同名增幅不能归给 9998。

**[预测](tests/gpt5/result/p4526/forecast/local/pairs.csv)与[旧档迁移](tests/gpt5/result/p4526/repanel/local/pairs.csv)。** 从单名物名末位和答案前 hs[0] 至 hs[39] 的 19 项颜色读出预报另一问序。相对零分差的平方误差下降 R，同名 0.631、0.786，换名双向 0.001、−0.049。原模型给 Saxifraga aizoides 和 Leptasea aizoides 四答黄，跨名公式全预报白。冻结后转旧 453 种，同名 0.750、0.799，换名 0.010、−0.004。164 种第三名为其子集，勿重计。保存系数按来源名、方向、问序区分。

**[保护预警](tests/gpt5/result/p4526/warning/local/pairs.csv)和[排序极限](tests/gpt5/result/p4526/frontier/local/pairs.csv)。** P4523 的 64 个外部选择器在 428 种上 53/27,392 误响应超 0.10，学名 14、另一名 39，无交集。hs[27] 回归命中 ammophilum 首要干扰却只覆盖 4/53，hs[33] 为 12/53。后者即使看过答案逐选择器调阈，覆盖九成时精确率最高 49.48%，旧 453 种最高 51.52%。仅限制对应分数排序，未测编辑损伤。

**[同色配对](tests/gpt5/result/p4526/separation/local/pairs.csv)和恢复入口。** 在同属同参考色且两个学名与两个俗名无交叉共享词元的 312 对中，字符 70.93%，开发选物名末位 hs[38] 为 69.75%，差值区间跨零。两种问序各自两条真边均强于两条错边仅 2/312。候选名单已给，不能证明单名寻址。复用 profile 的 train/test，trace 的 lens，forecast 与 warning 的冻结系数，separation 的 pairs、matched。只运行 verify，勿重采。下一阶段补跨来源同属异色和同色、拼写打平或误导、非白黄和可核验成熟果色，封存新科。先检验控制字符、长度、词尾及属偏好后内部信号能否独立预测分差和最坏误触。未过行为、跨名及保护条件之前，暂停同批择层调阈、9998 加量和持久改写。

## 90. P4527　拼写控制、单名定位与候选规模（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L7936) · [总核验](tests/gpt5/result/p4527/audit.json) · [脚本](tests/gpt5/p4527_audit.py)。** 离线，跳过中心查重、登记和归档。12 阶段 local 与 verify 以及两次本机核验，SHA-256 23f200e100aaec954abd285f000e998ec0e993396f715e32ec748522b6ca0373。AGENTS 第 17、18 条不变。仅花色，未动权重。

**[采集](tests/gpt5/result/p4527/capture/local/index.json)和[历史排查](tests/gpt5/result/p4527/exposure/local/conclusion.json)。** P4525 剩余候选，学名、俗名无词元重合，开发科之外，904 种中保留新 3 科 8 种未采，JUPA7 俗名尾空格未过首次 plan 跨度门，采集前剔除。Qwen3-14B CUDA 一次，895 种 217 属 69 科 3,580 题，沿用模板 2、4，41 处 × 4 位置 BF16，16 锚一致。103 种在 P4476 至 P4478 用其他问法测过，无完整输入重复，保留其余 792 种的单独复算。保留约 5.71 GiB，勿重跑 local。

**[原始行为](tests/gpt5/result/p4527/behavior/local/pairs.csv)、[定位](tests/gpt5/result/p4527/identity/local/pairs.csv)和[预测](tests/gpt5/result/p4527/color/local/pairs.csv)。** 开发 155 种中 95 种的 293 对拟合候选边。3,067 对同属且两名之间交叉无共享词元，联合公式配对率 69.89% 对词形 62.00%，增益区间 [2.92,12.90] 个百分点。1,036 对拼写弱时联合 51.58%，只用内部状态 61.86%。未过新属和严格选择。原模型 153/895 四答全中，异色 0/1,751 八答全中，本批无两端均中等以上支持的异色对。跨名内积一致性 0.117，剔除白黄仍 0.115，见[事后分解](tests/gpt5/result/p4527/origin/local/conclusion.json)。P4526 逐层法同名 R 0.688、0.770，换名 −0.002、−0.042。词形残差再拟合换名 −0.200、−0.157。勿把一致性当作已能预测个体花色。

**[冲突](tests/gpt5/result/p4527/competition/local/pairs.csv)、[固定背景](tests/gpt5/result/p4527/background/local/pairs.csv)和[扩库](tests/gpt5/result/p4527/expansion/local/cases.csv)。** 原联合分数双向两问序唯一第一 9/895。事后用开发 155 种扣除行列偏好升至 74，整库均值为 77。相加的行列常量无法修复 8,411 对冲突，唯一命中上界 535。加入 P4526 的 428 种与 P4516 的 453 种后，总计 137/1,776，原 74 种保留 54。扩库同色 2/5,181 同时八答全中且两株四次第一，均有拼写线索，弱拼写 0/1,713。异色 0/6,823 同时满足。仅作探索，不能改判冻结检验。

**恢复入口。** 先取 expansion 的 combined、fresh、priorWorst=1 且 worst>1 的 20 种，与保住首位的 54 种对照。拆解五处原生相似度的行列偏好和物种间交互，冻结单名预测后再开新材料。PSFA 和 PSTE4 八答白，扣偏后最差排名 56、19，扩库后 111、52。PSFA 以俗名触发 Coffea liberica 外部选择器 0.220，hs[33] 预警 0.096。[预警](tests/gpt5/result/p4527/guard/local/pairs.csv) 119/57,280 超限，hs[33] 命中 36/119。补双名无拼写优势、多来源同属异色和成熟果色。未过行为、跨名与保护门前停调层、阈值、B34/9998 剂量和权重写入。

## 91. P4528　扩库竞争、跨层分差与单独换名（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8001) · [九项核验](tests/gpt5/result/p4528/audit.json) · [第十项核验](tests/gpt5/result/p4528/isolate/local/index.json)。** 全程离线，跳过中心查重、登记与归档。复用 Qwen3-14B 花色旧场和本地输出权重，未新采、未改模型。九项 local、verify 及两次 [audit](tests/gpt5/p4528_audit.py) 的 SHA-256 为 71615e6032a2a6697b65abaa38907bd4b3d6ede982ad1cb9eeafc39b4692b269。追加 [isolate](tests/gpt5/verify_p4528_isolate.py) 的 local、verify 绑定该核验，索引 829c9530eaba7e44876b3d52bcde8d30bf36957722dfeab4701d50320ab46d68。保留约 353 MiB，已落盘仅复跑 verify。同机复算，已见样本。AGENTS 第 17、18 条不变。

**[失位](tests/gpt5/result/p4528/rivals/local/cases.csv)与[预测](tests/gpt5/result/p4528/predict/local/pairs.csv)。** 复原 A 库 74/895、合库 137/1,776。A 的 20 种失位关联 41 个目标与对手组合，最强新增对手同属 14/20，反向 B 仅 3/13。RATU 与 RARE3 八答黄，前者俗名到学名，拼写 +0.487，内部 −0.667，最终 −0.180。A 单名第一与第二差的 AUROC 0.716、0.708，除以第一与第十差后下降。合并四问按最小分差选 15 种仅预警 5/20。不可外推百万容量。

**[计分分解](tests/gpt5/result/p4528/attribution/local/pairs.csv)、[轨迹](tests/gpt5/result/p4528/trace/local/pairs.csv)和[坐标](tests/gpt5/result/p4528/coordinate/local/conclusion.json)。** 64 种校正组合中题末 hs[7] 背景校正平均边际贡献 +97，删除该处整项却丢 39 补 8。失位组题末 hs[34] 在最不利方向 18/20 支持对手，按终局选过对手，非层因果。该位置 132/170 的最大绝对分差项为残差坐标 731。末端只去 731，固定 RMS 分母后 11 组首选变 0/7,104，重算分母变 13。不能与 B34/9998 混用。[扣 47 维直接颜色词输出方向](tests/gpt5/result/p4528/color/local/pairs.csv)原 137 个匹配保留且增 9，外部选择器越线反由 119 增至 128。

**[固定尺度](tests/gpt5/result/p4528/normalize/local/conclusion.json)与[单独换名](tests/gpt5/result/p4528/isolate/local/pairs.csv)。** 去均值的余弦乘开发均方根长度乘积，联合词形。四次唯一第一 137→209，原有定位兼花色四答全中 30→39 但丢 5，未过门。同属同色联合 7/5,181，异色 0/6,823，后者原生八答全中仅 1 对。164 种历史学名组，固定尺度原 13 种首位。只换其他 163 种保留 13 并增 1，只换目标保留 0 并增 4，全部换保留 0 并增 2。仅换目标净差的整科 95% 区间上界触零，勿宣称普适或已识别原生地址。

**恢复入口。** [三名行为](tests/gpt5/result/p4528/third/local/cases.csv)按 method=candidate 去重，sixRight=True 的 19 种用于发现，保留其余 145 种并核对样本来源。用 [isolate](tests/gpt5/result/p4528/isolate/local/cases.csv) 的 onlyTarget 对照 onlyOthers，先分开问序与换名，检验各原生位置能否预测身份分差和同色误触。AMCA 六答红，单独换学名最差名次从 1 到 7。仅换目标前后 19 种中 8 种均在前十，不降低首位门槛。补多来源、三名、弱拼写、同属异色与同色的独立材料，现有 3 科 8 种保留。未过原生行为、跨名定位和保护门前，停调层、外部门槛、B34/9998 剂量与写入。此后仍按同色双向独立副本、重载改问、同物其他部位和近邻保护验收。

## 92. P4529　三名花色、问序与两路读数的选择性边界（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8071) · [核验](tests/gpt5/result/p4529/audit.json) · [脚本](tests/gpt5/p4529_audit.py)。** 离线跳过中心查重、登记与归档。Qwen3-14B 旧场 CPU 复算，11 项 local 与 verify。核验初次读错配对标记所在表，已纠正，随后两次核验 SHA-256 da46716484e5106b01e0526a65f1ec34d345affa842b1f5b698d1887365adca3。保留约 79 MiB，已落盘仅复跑 verify。无新采、原模型干预或权重写入，AGENTS 第 17、18 条不变。

**[材料](tests/gpt5/result/p4529/material/local/cases.csv)与[行为](tests/gpt5/result/p4529/natural/local/pairs.csv)。** 164 种每种现行学名、历史名、俗名各两问，另 78 个旧称属于其中 52 种，共 1,140 个不同输入。模板 2、4。六答全中 19 种，同属内置换期望 19.3167，单侧 p=0.747。多色属 9/116 对期望 9.3167。只有 6 个属的全中数量随置换改变。没有足够依据区分属级先验与个体知识。19 种里仅 SPVI 历史名与另两名都无共享词元。

**[换名分解](tests/gpt5/result/p4529/competition/local/pairs.csv)、[轨迹](tests/gpt5/result/p4529/trajectory/local/pairs.csv)和[预报](tests/gpt5/result/p4529/forecast/local/pairs.csv)。** 1,776 候选中固定俗名问序，学名换写与仅改序的绝对分差变化 0.633 对 0.118。正向平均分差降 0.324，其中正确边降 0.261，最高对手增 0.063 且区间跨零。hs[33] 直接代入预报外部公式的首选一致率 86.51%，仍需后层俗名库。[100 对同属同色且跨侧词元无重合](tests/gpt5/result/p4529/bridge/local/pairs.csv)题末 hs[34] 两名两问序成对和都胜 48，对内共用列偏置可行 11，逐名无偏置皆胜 2，兼十二答全中 0。

**[保护](tests/gpt5/result/p4529/guard/local/pairs.csv)、[选择器](tests/gpt5/result/p4529/selectors/local/cases.csv)与[反例](tests/gpt5/result/p4529/bounds/local/cases.csv)。** 旧 64 个选择器无同属对照。改用 164 个由现行学名及俗名四问拟合的外部选择器，沿用物名 hs[12] 与题末 hs[34] 两路乘积。主历史名两问皆排第一 93，均≥0.50 仅 10。所有历史名兼 1,612 种四问保护 ≤0.10 后仅 CAIN15、JUBE2、SOPI7，均保留种加词，兼六答全中 0。主历史名同属同色非目标越线 3/278，题末 hs[33] 预警命中 2/3。全保护库任意正增益事后至多 7 种可行。112/164 种至少有一问被非目标两路同时压过，六问全中占 15/19。仅同属同色负例仍有 69/138。限这两个有符号外部读数的逐项单调函数。

**恢复入口。** [bounds](tests/gpt5/result/p4529/bounds/local/panel.npz) 用 response、label、owner 按 cases 的 pIndex（本物种正样本局部序号）与 qIndex（全表序号）回查。AMCA 六答红，历史名 NP 两路 (0.10646,0.98179)，同属参考绿的 AMDE 为 (0.16058,1.03292)。分开对照同属同色具体反例。先检验 hs[27] 至 hs[34] 残差更新中哪些原生计算能预测或改变这组次序，按开发科冻结、独立科验证。补三名弱拼写、多来源同属多色与同色样本，增加属内置换确有辨别力的属。保留 3 科 8 种。未过自然行为、跨名定位与近邻保护前，停止对现有两路调强度、调阈值或增加 B34/9998 剂量，暂不写权重。

## 93. P4530　三名花色误选的原生残差来源与跨名称保护检验（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8142) · [核验](tests/gpt5/result/p4530/audit.json) · [入口](tests/gpt5/p4530_audit.py)。** 完全离线，跳过中心查询、登记和归档。Qwen3-14B BF16。10 个阶段均完成本地核验，late 再次启动被已有目录保护挡住，未覆盖。03:29 与 03:30 两次总核验 SHA-256 均为 b0bc333f55d72dd4cfd70cea3dc3f6ba1f263ef3220899229ece4244de678c67。约 573 MiB，保留复算依据。已有结果仅跑 verify 和总核验。AGENTS 第 17、18 条不变。无新盲测、因果干预或权重编辑。

**[输入索引](tests/gpt5/result/p4530/cases/local/cases.csv)、[补采](tests/gpt5/result/p4530/native/local/conclusion.json)与[预警](tests/gpt5/result/p4530/forecast/local/pairs.csv)。** P4529 的 6,932 条评估输入复算一致。全库 112/164 与同属同色 69/138 反例重叠。连同对照和双方换序共 786 个不同输入，复用 P4517 的 245 个，CUDA 仅补 541 个和 8 个锚点，hs[0] 至 hs[35] 四位置逐位一致。逐层重新选对手，hs[33] 预报全库冲突命中 109/112、误报 4，精确找回同一对问法 49。同属同色 69/69、误报 4、问法对相同 35。只预报外部选择器冲突。

**[自然增量](tests/gpt5/result/p4530/account/local/cases.csv)、[单元](tests/gpt5/result/p4530/units/local/pairs.csv)与[白色对照](tests/gpt5/result/p4530/late/local/pairs.csv)。** JAMU2 与 JAOF 均六答白。选 JAMU2 的历史名问法 123 对 124，从 hs[27] 到 hs[34] 目标减对手由 −0.02966 到 −0.16043，注意力 +0.01513、MLP −0.14589。AMCA 对 AMDE 由 +0.01427 到 −0.05113。同属同色反例 69/69 分差变差，换序 60/69，非反例对照 22/69。按终点选对，不推因果。B28/H6、B30/H5 在另 15 科同属同色的直接项重构 R=0.110，区间跨零，128 个 MLP 单元不及激活幅度对照。B34/9998 的白色直接差绝对均值 1.261，但它接收 hs[34]，不能导致此前失序。

**[固定算法](tests/gpt5/result/p4530/extra/local/pairs.csv)、[同一名称对的比较](tests/gpt5/result/p4530/trajectory/local/pairs.csv)、[仿射上限](tests/gpt5/result/p4530/envelope/local/cases.csv)与[排序上限](tests/gpt5/result/p4530/ordering/local/pairs.csv)。** 物名 hs[12] 与题末 hs[34] 两路乘积，或把题末换为独立 QR 读取 hs[34]−hs[27]，均只有原来的 3 种满足目标≥0.50、非目标绝对值≤0.10，兼六答全中 0。题末同方向八层和另四路合成共 13 项，仍有 28/138 种遇同属同色同一对手在全部四种问序配对上逐项胜出。允许逐种看完 8,208 行再取任意正负系数与偏置，13 路可排序 120 种、兼达门 3 种，加原始乘积变为 124 和 14，19 种六答全中里 15 和 1（JUAD）。两种白花各自作为目标均可排前，但全库保护下最弱响应上限仅 0.11173、0.19594。仅为这类外部公式的事后可行性，不能当编辑成功、可部署系数或模型容量。

**恢复入口。** 从 [ordering 逐目标表](tests/gpt5/result/p4530/ordering/local/cases.csv) 取 group=allProduct，gap≤1e−7 的 40 种先找超出这 14 项的身份信息。gap>1e−7 且 onUpper<0.50 的 110 种检验可事前预测的近邻抑制，先比较整段物名各词元和部位可见后的原生门控与词形、属级和乘积对照。按目标和竞争者家族隔离，禁用评估侧最优系数。复用旧场做发现，再补多来源、三名弱拼写与同属多色、同色对照，保留原 3 科 8 种。未过真实花色、跨名定位和全库保护前，停止本读数族调参、B34/9998 扫剂量及写权重。后续仍须同色双向独立副本重载改问与其他部位、近邻保护。

## 94. P4531　跨名花色定位的竞争抑制与原生条件检验（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8222) · [审计](tests/gpt5/result/p4531/audit.json) · [脚本](tests/gpt5/p4531_audit.py)。** 按用户指令离线跳过中心查询、登记和归档。Qwen3-14B。8 项 local 与 verify，另保留 1 个原始失败索引。03:52 与 03:53 同机总核验哈希均为 1db80e4897be35ffba059c1657803d091a12f2fe08181589295c328b183850ac。约 3.52 GiB。无新盲测、干预或权重编辑，AGENTS 第 17、18 条未变。

**[数据](tests/gpt5/result/p4531/material/local/pairs.csv)与[恢复](tests/gpt5/p4531_recover.py)。** 8,208 个旧输入，1,931 种。开发侧 89 个目标，检验侧 75 个目标，连对手按科隔离。CUDA 补采一次，35 个状态边界×4 位置与原场逐位一致，786 个锚点的两层头和 B33 乘积一致。原 [capture](tests/gpt5/result/p4531/capture/local/index.json) 在回读三份数组头 np.int64(47980) 时失败，未改原件。[recovered](tests/gpt5/result/p4531/recovered/local/index.json) 核过原始哈希、字节长度、状态与词元，使用 p4531_recover.arr31('span0')、span12、span20 以及 offsets31(docs31()) 读 47,980 个词元，标准 np.load 无法直接读三份跨度文件。另有 B20/33 题末门控、上投影、乘积，B28/30 全头。已有结果只跑 recover verify 等核验，勿重跑 capture。

**[竞争](tests/gpt5/result/p4531/competition/local/pairs.csv)、[近邻](tests/gpt5/result/p4531/protection/local/cases.csv)和[原生分解](tests/gpt5/result/p4531/anatomy/local/pairs.csv)。** 整段名 hs[12]、hs[20] 加 B28/H6、B30/H5、B33 乘积的共享公式，在检验侧加入竞争后正负排序从 11 到 15，同属同色有向误触 26/82 降为 16/82，但目标最低响应过线由 9 降为 6，同时过保护门仅 1/75，兼六答全中 0。换 B33 乘积为 up 同样 15 种可排序。交互项对实际花色分差的额外收益在检验科区间跨零。选 JAMU2 时，现行名和俗名四问最低 0.844，JAOF 现行名最高 0.054，改问历史名后分别为 0.208 与 0.553，两种原本都六答白。

**[上限](tests/gpt5/result/p4531/bounds/local/pairs.csv)与[逐例](tests/gpt5/result/p4531/bounds/local/cases.csv)。** P4530 的 110 是看完评估集能排序的上限。新主公式在 full 子组 100 种即使关竞争仍过不了 0.50，最弱全是历史名。另 9 种竞争强度上下界冲突，只有 SISE2 存在可行区间。evaluation 对应 39、6、1。两组固定规则均 0。110 中有 85 种存在非目标自身证据更强且所受竞争更弱，检验侧为 27/46，限制仅用这两个标量的单调映射。按全库比较时包含开发数据，所有事后系数禁用于部署。

**恢复入口。** 先从 material 的 origin、ids、owner、train 和 questions.json 复原角色。按完整名称留出，轮换现行名、俗名、历史名作为参照和查询，排除同名锚点自匹配。用旧场先比较新旧名称的逐词元对齐、整名均值、末位与拼写对照，分层核对同属同色和异色、种加词与词元重合，先预测最弱正例再核最坏误触。不调当前竞争倍率，不开原保留 3 科 8 种。补多来源、可靠异名与同属多色新材料，原生行为、定位和全库保护过门后才考虑同色双向重载改问。

## 95. P4532　花色身份跨名轮换与逐词元对齐的检验（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8276) · [主审计](tests/gpt5/result/p4532/audit.json) · [补充一](tests/gpt5/result/p4532/supplement.json) · [补充二](tests/gpt5/result/p4532/recurrence.json)。** 仅离线复用 P4531 的 Qwen3-14B BF16 旧场，跳过中心查询、登记和归档。12 项 local、verify，04:12、04:13 主审计同机两次均为 dcfb28d216fe2347bf7f27a7551176ee2d86faafb003cb873a6676523de0bc72。补充依次为 flower4532_bounds.py 和 flower4532_recurrence.py。已落盘只用 verify。无新盲测、GPU、原模型干预和权重改写。AGENTS 第 17、18 条未变。

**[轮换](tests/gpt5/result/p4532/rotation/local/pairs.csv)修正第 94 节的解释。** 164 种三名各两序，开发 89 种，检验 75 种，按科隔离。固定旧公式，74/75 三次均为留出名最弱。只比各名自己被留出的分数，最弱为俗名 70、历史名 5、现行名 0。自匹配仅作偏差对照。新 [11 种选择器](tests/gpt5/result/p4532/protection/local/pairs.csv) 三名同时排名第一仅 4–11/75。主方法拼写加整段与逐词元为 6/75，未过增益门。[预测最弱花色](tests/gpt5/result/p4532/forecast/local/pairs.csv) 35/75，恒猜俗名 37/75。JAMU2 六答白，留出俗名时身份分最低但原模型色差最大。

**[同属同色](tests/gpt5/result/p4532/samecolor/local/pairs.csv)与[上限](tests/gpt5/result/p4532/ceilings/local/pairs.csv)。** 俗名对双方学名无共同词元，native 用 hs[12]/[20] 整段均值、B28/H6、B30/H5 和 B33 乘积，在 33 对里双向两序都认对 14 对，同属同登记色内精确重排均值 17.24%，8 项校正 p=0.000364。事后分析，较纯整段 11 对的增量按科区间跨零。三名双向都认对且双方原六答都正确为 0 对。11 法全库统一排序均 0/75。每种每轮各给事后阈值只救回 tokensOnly 的 SISE2，原六答不全对。

**[下一步及反例](tests/gpt5/result/p4532/recurrence/local/cases.csv)。** native 的 12/75 三轮最高负例都是同一物种，10 个目标每轮均被压过，涉及 9 个同属背景种。JAFL 与 JAMU2 都被 JAEL2 压过。固定背景复用，回顾性命中不能冒充预报。用 roster 的 indices、offsets、owner、train，states 和 tokens 的逐序相似度，ceilings 的每轮正负极值恢复。先在开发科仅用两种参照和候选背景预测具体最强对手、最弱正例，隔离待预测名称及其响应，比较整名、词形与同属基线。旧测试科只作淘汰。补可靠多来源异名及同属异色独立科，保留 3 科 8 种。通过原生行为、跨名定位与全库保护后再做因果删除、救援和同色双向重载改问。

## 96. P4533　花色跨名干扰的双侧留出预报与分层检验（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8348) · [审计](tests/gpt5/result/p4533/audit.json) · [入口](tests/gpt5/p4533_audit.py)。** 离线跳过中心查重、登记与归档。Qwen3-14B BF16 旧场 CPU 复算，10 项 local 与 verify，两次同机总核验均为 47472b3c4d6bf3d832d40ddc1d450d84dd4c33da4ebbed77a17afbbc36faaec0。约 446 MiB。没有新盲测、GPU、干预或权重修改。AGENTS 第 17、18 条未改。

**[双侧留出](tests/gpt5/result/p4533/score/local/pairs.csv)。** 沿用 P4532 开发 89 个目标加 767 个背景，检验 75 加 1,000。两种目标名加每个背景的一种名称预报换名后 P4532 native 最强背景。六格共用目标。组合命中 63/450，直接沿用可见名排名 52/450，增量 2.44 个百分点，按科区间跨零。六格全中分别 1、5 种。题末 hs[28] 由开发选择，仅 48/450。JAMU2 的对手 JAEL2 两名首词均为 Jasminum。63 次里 20 次来自仅 3 个两名首词相同的对手。[排除共同词元](tests/gpt5/result/p4533/restricted/local/pairs.csv)后 39/405，保持无重合的属内重排均值 25.07，校正 p=0.0781。

**[实际花色](tests/gpt5/result/p4533/profiles/local/pairs.csv)和[同色供体](tests/gpt5/result/p4533/identity/local/pairs.csv)。** 参照相似度预测登记色分差误差 2.729，开发中位数 2.365。允许用另两名真实 11 组输出均值则降至 1.549。限制同属同色有对照的 37 种，自己的误差 1.664，用邻株为 1.755，按科差值区间 −0.086 到 0.290。不能归为独立个体记忆。JAMU2 俗名轮自己误差 2.501，邻株平均 0.688。

**恢复入口。** map 的 u、bg、origin，surfaces 的 X、Y 与 L，forecast 固定预报，outcomes 反向验收。layers 只存排名，禁止按检验侧换层。已运行项仅 verify。下一阶段先查 P4526、P4529 与本轮 profiles、identity，核实无给色、异名、部位与登记色。按科隔离，预先固定区分同属异色两株的色对，扣除开发侧共享倾向，检验未见名的个体残差与具体误选能否同时预报，配同属同色、交换和换序对照。原答错者另列。避免再做整体分差、同名自匹配或排名普查。材料不足先补独立整科，保留原 3 科 8 种。原生行为、定位和全库保护未过前不写权重。

## 97. P4534　同属异色植物的跨名分差、误选与原答覆盖（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8404) · [审计](tests/gpt5/result/p4534/audit.json) · [入口](tests/gpt5/p4534_audit.py)。** Qwen3-14B BF16 旧场 CPU 离线复算，跳过中心查重、登记和归档。12 项 local 与 verify，另做名录盘点。首次总核验读错留科数组的轴，仅改审计索引。重新求解最大差小于 9.58×10⁻¹⁴，修正后两次哈希同为 15c2fad5ccbb9b8af12f30699c86a7c47ef26e0b993e6e3479a445e2897820fe。结果 303,252,602 字节，无 GPU 重采、外部盲测、干预或权重修改。AGENTS 第 17、18 条不变。

**[原始表现](tests/gpt5/result/p4534/assignment/local/pairs.csv)与[反例](tests/gpt5/result/p4534/behavior/local/cases.csv)。** 开发 45 科 856 种，检验 44 科 1,075 种。无跨名称词元重合的检验异色对 4,308 对，796 种 107 属 33 科。固定两株登记色，逐株同向分差 x、y，相对次序 x>y 四条件都对 1,018 对，双方 x>0>y 全过仅 39 对，11 组全对 1 对，全词表唯一首词元八答全对 0 对。ALCR3 对 ALUR 的粉白选择全对，学名下 ALCR3 的紫胜粉，俗名下粉胜紫。允许每对知道答案后单独选一个共享偏移且忽略其他九色，[上限](tests/gpt5/result/p4534/intervals/local/pairs.csv)仍仅 162 对。非编辑结果。

**[辨别力](tests/gpt5/result/p4534/coverage/local/conclusion.json)。** 同色对照八答全对 466/3,208。同属异色中，双方各自稳定的 1,060 对有 1,057 对同答一色。稳定异色的 3 对均含 SOQU。逐对放宽到属内重分整套四答，也只有 139 对能找到所需两色。8,192 次属内重排有 78.98% 也得零。不能按独立样本解释零值或断言缺少个体记忆。较强登记色 395 对中二色过 17 对只涉 2 属，八答全中仍为零。

**[预报](tests/gpt5/result/p4534/contrast/local/pairs.csv)与[分解](tests/gpt5/result/p4534/shared/local/pairs.csv)。** 扣开发名型和问序均值后，共同偏好跨名余弦 0.677，个体分差 0.245。另扣词形的个体残差同名换序 0.953、0.959，跨名 0.230，属内交换均值 0.215，[六项校正未过](tests/gpt5/result/p4534/specificity/local/pairs.csv)。预报学名、异名残差误差 0.945、1.766，零分差 0.911、1.742。联合预报两问序分差符号和双方二色误选 25.20%、18.18%，较词形增益区间跨零。hs[28] 和 hs[34] 只作输出投影，不能定位因果参数。

**恢复与停做条件。** 已完成项只用 verify。pairs 的 U、pair、scope_primary，behavior 的 obs、top、D、T，prediction 的 pooled，specificity 的 mapping，coverage 的 tokenCounts 可复算。[事后名录盘点](tests/gpt5/result/p4534/supply/local/pairs.csv)由 [flower4534_supply.py](tests/gpt5/flower4534_supply.py) 单独复核，限 P4525 名录中 P4527 已见科且不在 P4531 的物种，最多 256 对，双方达到 strong 的 0 对。不要继续在这批数据上找最优层或调统一分数。下一阶段先找独立来源整科，核实名称、花部、状态和可接受多色。发现科单独校准首词元、完整色词和第三色，冻结异色与同色匹配对照，报告全量和可区分子集的独立属数及重排功效。跨名预报与原生行为有辨别力后再定位、删除与救援，之后才评估独立副本同色双向编辑、重载及全库保护。

## 98. P4535　花色原始证据、完整词与同色预测互换（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8449) · [总索引](tests/gpt5/result/p4535/audit.json) · [入口](tests/gpt5/p4535_audit.py)。** 离线跳过中心查重、登记、上传和归档。9 项 local 与 verify 通过，05:21 两次同机总核验哈希 38e298a378a21ddbb5e5ea5c0e1d0dd4ad7896797f01952b431bb2722097fc14。1,506,320,728 字节。Qwen3-14B BF16 CUDA 串行，补开发题续词和并列处末层投影，未新测检验科问句。无盲测、参数干预或写入。AGENTS 第 17、18 条不变。

**[资料](tests/gpt5/result/p4535/sources/local/cases.csv)与[可用范围](tests/gpt5/result/p4535/aliases/local/pairs.csv)。** 从 USDA、KO、NHM、NCSU、AusTraits 等本地原件重建。13,235 种有可连接字段，7,155 单色过门，657 两表一致，528 再去异名和花瓣、花冠异色提示。多表不保证独立。双名词元互斥的保守异色对 45 对 12 属 9 科，P4534 外科为 0。原 4,308 对按保守档只余 12 对 6 属 5 科。ALCR3 粉花仅 6/10，不足以据此判定真实知识错误。

**[完整词](tests/gpt5/result/p4535/calibration/local/conclusion.json)与[上限](tests/gpt5/result/p4535/bounds/local/pairs.csv)。** 原开发 856 种 3,424 问，首步分数前 15 列精确重现，16 题 41 边界各 4 位置一致。首步唯一与完整贪心色词编码有 158 处不同，154 处涉及首步并列，保持同样首步唯一性只差 4 处。枚举 401 处全词表并列，续写 79 处中 71 处所有最高选项给相同闭合色。开发四答全对 156 种、完整贪心 160 种、首步唯一且词尾并列均闭合同色 151 种。即便各题任意选最高分首词元并允许后续任意补对标准色词，检验八答可行仍 0/4,308，含词元重合仍 0/5,537。仅限当前题面、11 色、贪心首步，不能否定参数中有物体知识。

**[第三色](tests/gpt5/result/p4535/transfer/local/pairs.csv)与[交换](tests/gpt5/result/p4535/matched/local/pairs.csv)。** 预报两株两问序的最强非登记色和它是否获胜，旧组合预测对学名、异名分别 17.44%、11.21%，同属其他植物均值含回退为 21.90%、16.95%。同色 3,208 对原配 665/778 对命中，交换后其中 660/766 对仍中。原配独中 5/12，交换独中 4/5，按属等权差的科区间均跨零。CANU2 和 CASP 均登记紫，八次首词元都白，互换预测不影响竞争赢家。将有效个体增量与共享竞争分开记。

**下一阶段。** [三株清单](tests/gpt5/result/p4535/triples/local/cases.csv)同属 A、B 同色，C 异色。保守档 138 个组合只有 24 种 4 属 4 科，不能按 138 个独立样本使用。新双名且科外的两属均不直接采集，排除松属花部不匹配与 UTAM 语义色根、117/231 弱标签。优先补独立整科、异名和可接受花色集，按属与科核算配对功效。先校准真实原答，冻结后预报哪些题交换会失败及连续分差，再看早中层选择、干预及保护。现有项只 verify。开发续词读 words/local/tokens.json、g1、g2，已完成 41 层采集。并列读 ties 的 items 与 maxima，首步索引是 P4534 全名册展平，后续是开发子集展平。名单及终点可复用，无需重采或改判。

## 99. P4536　同属三株的分差与四株颜色归属（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8498) · [总索引](tests/gpt5/result/p4536/audit.json) · [入口](tests/gpt5/p4536_audit.py)。** 离线跳过中心查重、登记、上传和归档。复用 Qwen3-14B BF16 旧场，CPU 9 阶段 local 和 verify 通过。05:42、05:43 两个进程同机复算哈希 f4bb67600679cb37e57d2d62e5c53babbfc284aa44d4bdb526b21749a6e07b62。结果 115,391,167 字节。没有新盲测、模型前向、参数干预或写入。AGENTS 第 17、18 条不变。

**[供给](tests/gpt5/result/p4536/supply/local/pairs.csv)与[词典线索](tests/gpt5/result/p4536/lexicon/local/cases.csv)。** 从本地 WordNet 植物义精确接入 372 条，56 条支持登记色，6 条冲突，另有 242 个待核异名。原保守三株 138 组、4 属 4 科。乐观地允许词典补支持也仅 139 组，新增旧科 Verbesina 的 VEAL、VEHE 黄花配 VEWA 白花，未测。P4534 科外两档均零。不能把词典和原登记的相符当独立植物观察。一般档已索引未问过的 592 组三株也都在旧科。

**[原答](tests/gpt5/result/p4536/natural/local/pairs.csv)与[预报](tests/gpt5/result/p4536/score/local/pairs.csv)。** 旧检验科 726 种 75 属 29 科的 50,134 个组合折合 2,876 个同色 AB、10,056 个不同 (A,B,d)。A、B 登记 c，C 登记 d。12 问原答及最宽前缀上限均无整组通过。两色分数中 A、B 始终高于 C 有 4,552 组，其中 1,449 组换名两问序均反转，例见 panel 与 natural 的零基第 8141 组鼠尾草。先平均同一 (A,B,d) 的 C 再属等权，科重抽。同名换序保持 A、B 分差方向为学名 88.45%、异名 90.11%。换名两问序都保持 49.27%，都反转 31.62%，成对随机交换基准 40.45%。八核组合报学名 44.38%、异名 45.06%，平均绝对误差 0.950 / 1.578，零差 0.827 / 1.570。预定八项比较无一通过。另做的开发属内去均值与单系数缩放均不解决。

**[配平](tests/gpt5/result/p4536/quartet/local/pairs.csv)与[功效](tests/gpt5/result/p4536/precision/local/pairs.csv)。** 换名保持减反转 +17.65 点，扣拼写预测后 +6.78 点，区间跨零。探索性同属两对花换登记色，在完全相同的九个第三色上比较，149,777 组实为 527 种 38 属 21 科，原配比交换 −1.71 点，科区间 [−11.90,+8.40]。在同一批四株上用两登记色对比另 36 个无关色对，差 +1.83 点，区间 [−10.60,+17.02]。不能从名字重复性推出个体事实。保守四株只有 1 组，强档 4 属。原配对交换粗略可检出差约 14.25 点，未排除小效应。

**下一阶段。** 不从已开封旧科挑高分对作确认。先补不同科、独立整花实测、可接受色集合与无泄露别名，分清花期、品种、花部。预留同属二加一与二加二并按整科隔离，20 属 10 科仅作起步，按配对设计复核 5 点功效。先验证原模型能自然答对，再冻结预测跨名分差和哪一对会换错，最后才推进早中层选择与双向编辑保护。旧结果只 verify。材料见 panel/local/panel.npz，实测见 natural，来源名预测见 forecast，逐科删除见 precision/local/cases.csv，四株索引见 quartet/local/panel.npz。不要重跑既有采集、用字典替代生物学复核或增加 C 的重复数冒充功效。

## 100. P4537　整花资料重建、答案冲突与标签修复上限（2026-12-20）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8572) · [总索引](tests/gpt5/result/p4537/audit.json) · [入口](tests/gpt5/p4537_audit.py)。** 按用户要求离线跳过中心查重、登记、上传及归档。Qwen3-14B BF16 已暴露旧场，CPU 12 项 local 和 verify 通过。06:03 至 06:05 三进程同机复核总索引 81c667102cdbfe4e97afd4cad55f1d78b051507fe4f02c1a761220c4d3f443e4，留 107,692,678 字节。初版 grouping 元组回读不等标失败，使用 grouping_v2。数组与结论哈希一致，失败版只清除重复数组。未做新模型前向、盲测、权重编辑。AGENTS 第 17、18 条不变。

**[名册修正](tests/gpt5/result/p4537/repair/local/cases.csv)和[独立范围](tests/gpt5/result/p4537/revised/local/pairs.csv)。** USDA 原表可严格 UTF-8 解码。区分作者缩写 f. 与种下等级，先判等级再索引双名。原 P4535 的 13,235 种全保留，另接入 3,823 种。旧场 23 种缺行补回 21 种，CAFR3、RUHU 的误用名碰撞仍隔离。词典和花部提示不作整花证实，主色以外未列出颜色的次数不作别色。双名未问过有限色集三株扩至 27 属 16 科，整科外仅兰科 Spiranthes。SPDE6、SPEA 白和 SPBR 黄均为 NHM 单表，SPEA 花瓣另见绿。两表档科外双名三株和四株都为零。此表是资料线索，合格观察及功效仍缺。

**[词尾](tests/gpt5/result/p4537/violet/local/pairs.csv)与[上限](tests/gpt5/result/p4537/bound/local/pairs.csv)。** 开发首选 v 的 106 问都续作 violet。检验唯一 v 的 148 问未续写，含并列共 178 问。即使逐问可择蓝或紫，保留登记色上限为 7 对、6 组三株、0 组四株。原 11 色按任意并列前缀补全，允许每组事后任意选两个互斥色集，4,308 对中最多 95 对，50,134 组三株中 656 组，149,777 组四株中 3 组，后者仅茄属 5 种。原标签仍须各归一侧时分别为 54、217、0。上述均非成功编辑或事实正例。

**[同色冲突](tests/gpt5/result/p4537/collision/local/pairs.csv)和[最低错误](tests/gpt5/result/p4537/contrast/local/pairs.csv)。** 重点读 freePrefix。令任何非标准整词首选可自由算作任一色。登记异色对中 3,888 对在相同名型相同问序至少一格同答一个唯一基本色，原始 90.25%，属等权 95.97%。再合并问序增加 19 对，只跨名才出现的增加 119 对，余 282 对有互斥分解。双方都不登记白的 2,218 对中 1,283 对同格都白。枚举 2,046 种分配后每组平均仍有至少 2.62/8、3.32/12、6.63/16 问不相容。用作检查 P4536 鼠尾草四株的零基索引 45969，B 与 D 用俗名先物名都答紫，D 红仅 1/1。三株在 P4536 全场索引 8141，在本轮 evalTriad 是 4494。配对评估只限互斥集合。

**[四株三种分组](tests/gpt5/result/p4537/grouping_v2/local/pairs.csv)与下一步。** 固定植物和问法，以原首选同色次数比较三种二二分法，并列均分。38 属 21 科，正确配法 36.12%，科区间 [33.04%,40.54%] 包含随机 1/3。三法全同分 54.10%。先用修正名册做资料补证，核对地区、花期、品种、整花与独立来源。新整科样本先冻结完整色词、violet 和非色回答口径，按 5 点效应验功效，20 属 10 科仅作初筛。先过单一名型自然异色区分及同色保护，再查换名损失和个体分数。未通过前不重搜旧场层或统一调分，不升级 9998 及写入结论。旧结果只 verify。

## 101. P4538 同属花色资料与单株辨认（2026-12-20 06:29）

按用户要求完全离线，无中心操作。[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8660)与[本地总索引](tests/gpt5/result/p4538/audit.json)对应。P4537 父链、Qwen3-14B BF16 原分数和 13 个阶段均复算。两次新进程 [p4538_audit.py](tests/gpt5/p4538_audit.py) 同得 f3a242ee6e53b42cd9c28a3c1b6485232824a57b04f5d626a8232f826575e27f。88 文件 70,150,544 字节。同机旧数据分析，未开封、未做新模型前向或改写，已完成项只 verify。AGENTS 第 17、18 条不变。

**[逐属资料清单](tests/gpt5/result/p4538/queue/local/cases.csv)是下一步入口。** [182 种来源](tests/gpt5/result/p4538/sources/local/cases.csv)覆盖 27 属三株 1,144 组，四株 581 组。去除部件异色、无法判定和异名冲突后，三株 18 属 12 科，四株 6 属 6 科。无一组全员达到两表口径。18 个三株代表的 54 种有 44 种缺这一条件。整科未见的 6 组三株都共用 Spiranthes brevilabris，严格整花剩零。不要把空花色行、异名、词典、唇瓣和整花合并作多份独立证据。

**[异色两株](tests/gpt5/result/p4538/pairs/local/pairs.csv)和[换入供体](tests/gpt5/result/p4538/anchor/local/cases.csv)。** 原首选仍是 0/4,308。给出正确两色只验方向 1,018 对全对。不给色名，取两株 11 色分数差的最大和最小项，学名与别名各两问全对 5 对，属等权置换 p=0.122。5 对全含 Salvia elegans。换掉另一个物种，用余下 18 种平均，5 对仍给红蓝，反向换掉它是 0 对。换入登记红的 S. disjuncta 也会判成蓝。外部算分成功不足以证明两株各有可读记忆。

**[四株](tests/gpt5/result/p4538/geometry/local/pairs.csv)与[联动置换](tests/gpt5/result/p4538/linked/local/pairs.csv)。** 合并四格的三种分法正确份额 30.58% [21.73%,42.36%]，随机 1/3。330 种二二配色逐格全中 13/149,777。11 组 Salvia 共用 S. elegans，2 组 Penstemon 共用三种。32,768 次置换中原始次数 p=0.0124，属与色对均衡 p=0.1271。局部聚集值得保留，不能当 13 次独立复现。

**[条件名次](tests/gpt5/result/p4538/restricted/local/pairs.csv)与[单株得失](tests/gpt5/result/p4538/switch/local/pairs.csv)。** 登记均非白非黄的 1,508 对里，扣除拼写预测后，别名正确定色在 110 种中平均第 44.05，随机 55.5，学名第 53.09。子组事后追查，直接名型差局部校正 p=0.0918。324 种四问全对 22 → 45，净增 23。属内打乱对应关系的期望净增 23.84。属等权超额变化 −0.71 点 [−3.75,+2.02]。不能以总命中增长判断逐物种辨认。

**后续条件。** 先补整花观察、来源独立性、地区、品种和花期。新科样本冻结完整色词、violet 和非色回答。按科估 5 点效应的功效，20 属 10 科仅初筛。核心量为自然单株正确率超出同属联动置换期望多少，双名型分别确认、同属至少两色、去掉最强个体和异色供体替换作反例。未通过前不升级层定位、9998、持久写入或百万容量结论。

## 102. P4539 颜色干预边界复核与茉莉诊断设计（2026-12-20 06:52）

**本节更新第 101 节及更早的执行顺序。** [GPT5 方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L8716)为规则复核与设计，本轮未运行模型。AGENTS 第 0 节第 17、18 条未禁止颜色目标内的可逆诊断。P4528–4532 部分收尾将跨名、保护和原生行为全部过门作为任何消融的前提，现收窄至正式机制升级与编辑准备。诊断和独立资料补证并行，仍按各自主张执行基线、候选冻结、留出、功效、对照和资源检查。无长期规则变化，不重启其他任务。

**[清单](tests/gpt5/result/p4539/proposal.json)与[核验脚本](tests/gpt5/p4539_plan.py)。** 项目 .venv 的 python -B -X utf8 -u tests/gpt5/p4539_plan.py verify。清单 SHA-256 为 9efa188781249cce325c733163c4dd5ba7fa7a5ab9437e296b101fd543540cf9。只读旧材料元数据，状态 planning_only。P4531/material 题号 7176–7183 与 122–125 共 12 题。JAMU2、JAOF 属于发现例，123 对 124 混入问序，固定同名型、同序双向对比。P4530 的 128 单元合计未胜激活幅度基线，前三名不能直接当因果位点。731 为 P4528 的残差坐标。9998 无法造成上游 hs[34] 的错排。

**下一轮。** 对照 P4510 原位交换、P4511 双头供受体和 P4530 原生采集。优先完成同值回填、原生 BF16 重放、对照编号与剂量、分片核验、按科功效和预算预检，按当轮适用流程冻结。双头 B28/H6、B30/H5 在 O 前阻断，保持阻断时依次回填 B31/13774、B32/12687、B33/16918 的干净乘积。比较同株异名和异株同色，双头完整时重复供体钳制。白黄分差、11 色完整分数、实际答词、固定外部选择器分开判。只有探针变化不升级；双头有效而三单元无恢复则停该中介假说。B34/9998 只作下游对照。

**范围与停止。** 796 种 107 属 33 科的每种一问用于规划主效应，787 种同色池有重叠，均非新盲测。5 点差、翻转率 .10 时独立近似需 314，12 道重复题不能单独支持群体判决。救援交互须另估功效。保持第 101 节的独立整花补证和 3 科 8 种封存。未完成选择性、保护和未见预测前不推进双副本持久写入。

## 103. P4540 双头阻断、三单元救援与同色双向实测（2026-12-20 07:34）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8752) · [本机清单](tests/gpt5/result/p4540/audit.json) · [执行方案](tests/gpt5/result/p4540/eval/offline_plan.json)。** 第 102 节的实验已做，停止重复。Qwen3-14B BF16，RTX 5080 四次 CUDA 串行共 551.68 秒，离线跳过中心查重、登记与归档。P4531、P4534 已见英文整花材料，开发 1,484 问，主运行 3,776 问 32 条件，588 次完整序列抽查末层逐位一致。两次本机审计相同，SHA-256 为 7491a143620a6dc35d31bf391d1997cf51a9a8bb141f0e1df2c923acf0394337。项目 .venv 的 python -B -X utf8 -u tests/gpt5/p4540_audit.py 复核，PYTHONPATH 含 tests/gpt5 和仓库根。未做新盲测、持久编辑或独立节点复现。

**[双头](tests/gpt5/result/p4540/eval/analysis/effects.csv)。** 末位 B28/H6、B30/H5 依次在 O 前清零，796 种学名 NP2 的 11 色首选变 181 个，登记命中 280→312，35 失 67 得，净 +4.02 点，按科 95% 区间 −0.50 至 +8.96。预定下降 5 点未过。白花贡献净增 31，学名换序 243→236。[同属异色](tests/gpt5/result/p4540/pairs/selection.csv)主问双方均对反由 153/4,308 降到 117/4,308。对内共同变化能量约 94.6%，[跨题统一调分](tests/gpt5/result/p4540/mean/contrasts.csv)对双头位移 R=.104。不能据此说纯粹统一偏置，也不能把剩余部分归给个体记忆。

**[救援](tests/gpt5/result/p4540/eval/analysis/recovery.csv)。** 保持双头阻断，按顺序回填本题 B31/13774、B32/12687、B33/16918 的自然乘积。按属等权的 11 色去均值距离恢复仅 0.04% [−1.22%, +1.56%]，未达 20%，改选中仅 14/181 回到原首选。[同色双向](tests/gpt5/result/p4540/pairs/bidirectional.csv)用本种异名对同属同色异种，扣除双头完整时的供体差。358 对四格无稳定双向优势，自然剂量全格匹配仅 1 对。追加[只衰减的等幅增量复测](tests/gpt5/result/p4540/equal/analysis/summary.json)，实测写入强度相差不超过 5% 的 1,402 格中 7 格双向超过 .10，全部四格通过 0/335 对。23 对资格不足。属于补充诊断，不能宣称无个体信息或已做双副本改写。

**[两种茉莉](tests/gpt5/result/p4540/eval/analysis/jasmine.csv)。** 原始、阻断、三乘积本题或跨名同色回填均 12 问答白。仅关闭 B34/9998，严格[答词与边界](tests/gpt5/result/p4540/literal/local/tokens.csv)为 7 白、3 粉、2 并列未定。796 问选白 317→41。双头阻断时只回填 9998，平均恢复 5.27%。能影响白色竞争，未定位个体存储。

**下一阶段。** 优先复用 eval/local/scores.npz 中 F、H28、H30、H 的去均值分数，分离单头可加部分与两头交互。开发侧冻结，按科隔离检验共同变化和同属异色差异能否跨名称、跨问序预报，比较词形、长度、原始分差与统一调分，联合核算同色误伤。预报不用待预测的干预后真值。若有增量，结合第 74 节 P4511，分别定位物名词片的注意选择和内容写入。否则回查早期名称汇合和偏色竞争。并行保留第 101 节独立整花资料补证。两个目标仍未完成。AGENTS 第 17、18 条范围未变。

## 104. P4541 双头协同与名称末词元的前文读取（2026-12-20 08:36）

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8805) · [本机审计](tests/gpt5/result/p4541/audit.json) · [复核程序](tests/gpt5/p4541_audit.py)。** 用户要求离线，跳过中心查重、登记、上传及归档。Qwen3-14B 英文整花旧材料。成功 CUDA 四次日志共 774.10 秒，另有首轮失败约 104 秒。13 个成功阶段，失败目录 bridge、route、trace、impact 不用，分别改读 bridge_fixed、paired、trace_fixed、impact_fixed。两次本机复算清单 SHA-256 均为 0983ba41a5f7b4729845443eaa44f31795726986016eda3c0c15c600e224a3db。仓库根 .venv 的 python -B -X utf8 -u tests/gpt5/p4541_audit.py，PYTHONPATH 含项目根和 tests/gpt5。

**[双头阻断](tests/gpt5/result/p4541/law/local/factor.csv)和[精度](tests/gpt5/result/p4541/split/local/parts.csv)。** B28/H6、B30/H5。R 为相对零变化的平方误差改善。796 种学名 NP2 单头变化相加重建联合变化 R=.972，实际改选 181 中重现 161。4,308 对同属异色差异 R=.641，仅提高读出精度 .861，固定原生前缀状态从 B28 提高后段精度 .947。不能把小的非加性项直接当身份。固定第二头干净输出只解释部分交互。干预前预报未达跨名门，事后相加不可当独立预测。

**[物名交换](tests/gpt5/result/p4541/paired/local/paths.csv)。** 同属两名称分别等长的 413 异色对、313 同色对，共 475 种。仅换两头的物名 K 与 V 对整头换入的颜色位移在异色四格 R=.857–.941，对完整换物种仅 .195–.317。B28 固定查询的选择与内容[交叉项](tests/gpt5/result/p4541/interaction/local/interaction.csv)能用 Δa·ΔV 复算，这属于局部计算关系。完整头的差异换序可迁移，换名 R 皆负。413 对没有一对原生四格双方都正确，无法验收跨名双向改色。同色有 41 对在至少一个原本正确的接收条件受损。

**[同一词元](tests/gpt5/result/p4541/impact_fixed/local/effects.csv)与[前文区段](tests/gpt5/result/p4541/epochs/local/windows.csv)。** 名末 ID 相同的异色别名 382 对，hs[0] 互换不动，hs[12] 互换只经上述两头名末 V 影响答案，对直接换名末 V 的效果 R=.820/.780。三段全因子干预把名称末词元在 B0–3、4–7、8–11 读取的前文换成对方。三段全开逐位恢复供体 hs[12]，单段均未过主导门。B4–11 联合对三段全开的下游分数变化 R=.818/.812，同色 .779/.789。分母不同，不能连乘或当作存储占比。莎草 1010/4458 原白绿，hs[12] 后绿绿，换序原本均白。示例与完整逐题数据见 impact_fixed 和 epochs。

**下一步。** 停止重复全头交换和这八个区段组合。复用 source/local/patch.npz、early/local/partial.npz、windows/local/window.npz、P4531 已恢复场，先控制名称共享词片、原始分差与属，测跨名预报和同色误伤。围绕 B4–11 只补先前差异词片、相同词片各自提供的 K/V 及候选头组消融和补回。只有跨名胜词形对照才讨论个体地址。第 101 节独立整花补证与自然行为校准保留。没有新盲测、持久编辑或重载验收，两目标未完成，AGENTS 范围未变。

## 105. P4542 词嵌入、第一块与中层的前文读取

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8854) · [完整审计](tests/gpt5/result/p4542/final.json) · [复核程序](tests/gpt5/p4542_audit.py)。** 用户授权完全离线，跳过中心查重、登记、上传及归档。Qwen3-14B BF16 旧英文整花材料。5 次串行 CUDA 日志共 1005.06 秒，13 阶段。audit.json 仅为前 11 项快照，后加 chain、endpoint 后两次完整本机复算 final.json 均为 d6d40765731728b8dfd7414b03e27dec36ee92f85d19c7581e5d52cc6b0ce509。复核在项目根用 .venv 的 python -B -X utf8 -u tests/gpt5/p4542_audit.py，PYTHONPATH 含 tests/gpt5 和项目根。各阶段 local 目录保留原件，只复算 verify。

**[嵌入与第一块](tests/gpt5/result/p4542/isolate/local/blocks.csv)。** P4541 复用 749 个同末词元对单元、426 种。以下默认俗名异色 382 对，顺序 NP2 / PN4。先在来源词片交换嵌入，名称末位仅 B4–11 读取其前文，最终仅沿 B28/H6、B30/H5 名末 V 两边传入。全开 W、干净 F 对 P4541 的 windows 6、0 逐位重现。下文 R 为相对不变时重现 W−F 的平方误差改善，非准确率。固定来源 B0–3 的注意力或 MLP 后最终 R 分别 .036/.068 和 .011/.027。逐块固定时 B0 对 hs[4] 的影响最大，单位方向重算仍成立。

**[首块到答案](tests/gpt5/result/p4542/endpoint/local/paths.csv)。** 只固定 B0 中前文的 V，最终 R=.231/.213，只固定首个不同词片 V 为 .515/.519，固定整个前文 MLP0 写入 .089/.080。V 固定再补回供体真实 MLP0，R=.930/.932，等幅错向 .287/.243，两个问序和两种读出精度均过预设门。异色改选重现 34/39 和 13/14，额外改选 16 和 0。同色也恢复 .879/.880，原来答对的有向条件损伤 13/212 和 7/148。支持来源 V 经 B0 注意力与 MLP 写入影响局部效应，整段补回不能证明唯一性、物种寻址或颜色存储。

**[名称末位](tests/gpt5/result/p4542/effects/local/effects.csv)。** 只读不同词片 R=.826/.827，单换 V .722/.703、K .252/.266。只换原始嵌入差 −.003/.016，换去掉原始行差的加工状态 .952/.946。开发科冻结的 16 头 R=.399/.416，胜等数随机及高幅值，但剩余 304 头仍 .708/.681。两边真置零候选 .561/.520，随机 .819/.792。其余 304 头加供体名末 MLP 写入可到 .905/.898。这是供体辅助的条件性救援。停止扩扫头或把 B11/H33 当作单一地址。

**[事实方向](tests/gpt5/result/p4542/direction/local/direction.csv)与[偏好](tests/gpt5/result/p4542/preference/local/preferred.csv)。** W 对参考色的平均增量 .004/.014，属内置换 p=.440/.391，双向两序都正 104/382。双方原本都对仅 8/0 对，未双向改对。同色 276 对，原答对后受损 11/212 和 6/148 个有向条件。换序后同俗名首选色方向均值为正，换学名的模型偏好有弱线索。以 hs[12] 加词形及平均嵌入[跨名预报](tests/gpt5/result/p4542/transfer/local/transfer.csv)双头阻断差，4,308 对四格 R 都负。莎草 1010 的白减绿由 +.4982 到 −.0015，读出改高精度后仍 +.0144，不是稳定改色。

**下一步。** 不重复上述完整条件。复用 blocks.npz、input.npz、causal.npz、chain.npz、P4531 的 span0/12。先按同属、同色、等词片、自然分差匹配，在开发科分离首个不同词片 B0 自位置 V 与对其他位置的贡献，沿 O、MLP0 的 gate/up/down 预测少量原生单元。须胜预算相当的随机、错配、词形和错向对照，并同时看来源状态、名末、最终分数与同色误伤。不能跨名时收窄为名称加工。并行补整花参考与自然行为基础。仍保留 3 科 8 种，未持久改写或重载，两目标未完成，AGENTS 长期范围未变。

## 106. P4543 词片自读取、B0 近似公式和稀疏救援

**[GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L8916) · [完整审计](tests/gpt5/result/p4543/final.json) · [审计程序](tests/gpt5/p4543_audit.py)。** 用户授权离线，跳过中心查重、登记、上传及归档。10 阶段，4 次成功 CUDA 日志共 669.07 秒，另一次中断约 63 秒。最终本机复算 SHA-256 c6597380e430099d613277d4d2a35ce3466ae41d87254ddc4402b43cb6ed8145，核对 448 个恢复度与损伤。用项目根 .venv 的 python -B -X utf8 -u tests/gpt5/p4543_audit.py，PYTHONPATH 含 tests/gpt5 及根目录。causal 在 B2 基线不一致，改读 replay。estimate 沿用 96 个例值失误，改读 scored 的 64 例。audit.json 是早期快照。matched 为额外 52 对配对复核，用 tests/gpt5/p4543/matched.py verify。项目盘保留 20 GiB，当前余约 25 GiB，按剩余峰值检查。

**[源词片读取](tests/gpt5/result/p4543/operator/local/effects.csv)。** 同 P4542 旧 Qwen3-14B 英文整花，R 为重现局部 W−F 的平方误差改善。俗名异色 382 对，斜线为 NP2 / PN4。仅开放来源自身 V 为 .843/.858，严格较早 V 为 .332/.256。开发集对角权重>.70 的 8 头为 .805/.833，其余 32 头 .439/.406，互补上界不足以判独占。以开发科固定背景和每头系数代替 B0 的上下文读取，变化位置从嵌入经真实 V/O 和 MLP0 估计整个状态，未变位置保留 F，后续照常运行，最终 R=.848/.855，胜统一系数、错位、去注意力三个基线。分组 V 使线性项可写成 L 乘 R 两个矩阵，内宽 1024，平方奇异值累计九成需 484 项。见 [formula](tests/gpt5/result/p4543/formula/local/summary.json) 和 map.npz，不是整块秩或知识容量。

**[预选 256 个单元](tests/gpt5/result/p4543/scored/local/effects.csv)。** 从固定 V 的 P 出发，每个位置按预测门控乘积差的绝对值乘 down 列范数选取。固定名单补真实值 .386/.367，嵌入预测 .592/.585，保留题干和当前词片预测 .679/.697，事后选并补真值 .878/.871。预选与事后区分。莎草首差 9413 的估计 1.725 对实测 1.637，后续 12510 为 −4.413 对 −1.996。题干预选在同色原本答对的有向条件中损伤 13/212 和 6/148，参考花色方向增量区间含零。

**反例与下一步。** 379/382 俗名对从第一词片就不同，题干加自身在该位置就是完整可见前缀，后续不同词片的 NP2 名单重合率仅 .430。学名 56 对全部在后面才不同，固定公式降至 .384/.415。[同样的 52 对](tests/gpt5/result/p4543/matched/local/matched.csv)中俗名 .742/.789，学名 .459/.439，NP2 差的区间含零。先复用 replay、heads、frame 的 units.npz 与 intervene.npz，控制位置、词频、同属和原始分差，分离更早名称词片对 QK 分母和 V 内容的贡献。预报 B1–3、名末、最终分数、跨名及同色近邻误伤。停止重复首词片对照。无跨名事实地址、百万容量或持久编辑结论，未开封 3 科 8 种，AGENTS 长期范围未变。

## 107. P4544 相同词片重新读取前文及名称迁移的边界

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L8977) · [审计](tests/gpt5/result/p4544/final.json) · [复算入口](tests/gpt5/p4544_audit.py)。** 本轮完全离线，未查中心、登记、上传或归档。旧 Qwen3-14B 426 种、2,996 有向行，4 行补齐排除，3 科 8 种仍封存。12 阶段，4 次串行 CUDA 日志 753.59 秒，复核 896 组 R 及损伤、96 个再形成 R。SHA-256 726a550d0a8f1b549dc84601bd6fc6e3ac49dd83b01c4c527130f3b61cffb2f7。项目根 .venv 的 python -B -X utf8 -u tests/gpt5/p4544_audit.py，PYTHONPATH 含 tests/gpt5 和项目根。accuracy 初次统计导入过深，调整导入顺序后已复算，无失败的模型读数。每组 hs12、h40 只保存新增列，前四列从 P4542 chain 的 0、1、4、5 补回。余约 22.2 GiB，严格保留 20 GiB，后续先预算剩余峰值。

**[一次清除](tests/gpt5/result/p4544/scores/local/effects.csv)与[逐层阻断](tests/gpt5/result/p4544/regen/local/conditional.csv)。** A 为物名首个不同词片，B 为后续仍不同者，C 为首差后相同且不含名末者。两种莎草 1010/4458 的 274 属于 C。354 对有 C 的异色俗名，数值按物名先 / 部位先。hs[1] 将 C 清除，A/B 保留变化，C 相对 W−F 的恢复度在 hs[4] 为 .755/.761、hs[11] 为 .952/.952。把变化的 A/B 传向 C 的 K、V 逐块固定，C 差异始终零，原生最终仍 .724/.719，其他路径保留。以全开放减全固定为新目标，hs[11] 只开 V 为 .822/.814，K 为 .133/.138，固定 C 的 MLP 写入 .156/.154，仅 B1–3 开 .225/.220，仅 B4–10 开 .854/.857。支持重复读取和局部写入。只开 V 到原生最终下界 .495/.470，严格优势未过。勿混用两组分母。

**[嵌入近似](tests/gpt5/result/p4544/accuracy/local/effects.csv)与[迁移反例](tests/gpt5/result/p4544/length/local/scale.csv)。** 382 对俗名，前文 QK 每头 16 坐标配 256 单元，最终 .874/.866，没胜错配 K。改用题干、自身和紧邻前一片重建整个 B0 后走真实网络，最终 .951/.948，名称第三片或以后仍有差异的 153 对为 .937/.933。学名 56 对仅 .423/.510，有 C 仅 3 对。相同 52 对跨名直接移用实测 W−F 四格全负，按科留一校准幅度也未胜零。[同色预警](tests/gpt5/result/p4544/guard/local/risk.csv)近一片整块法报中 5/11 与 6/6 个 W 误伤，物名先的双方原答对后受损 2 对均漏警。无安全改色、持久编辑或百万容量结论。

**下一步。** 优先复用 routes、predict、rebuild 下的 intervene.npz、units.npz 和 rebuild 的 conditional.npy。固定同属同色、长度、频次代理、前缀及起始分差对照，比较同物种双名与错配物种，定位哪些 B4–10 的 V/O 写入和 MLP 增量能跨名预测名末及真实颜色方向。保留近一片基线和错配 K/V，若仍无跨名增量，停止在此路径加坐标，补可核实的双名自然答对与同色材料。两目标均未完成，AGENTS 长期范围不变。

## 108. P4545 名称前文怎样进入名末，回答位置还读了什么 [2026-12-20 10:22]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9048) · [本地核验](tests/gpt5/result/p4545/final.json) · [复算入口](tests/gpt5/p4545_audit.py)。** 离线，未连中心、登记或归档。Qwen3-14B 旧题 475 种、同属 413 对异色和 313 对同色，双名称、双问序、双向 5,808 行，无补齐。开发 25 科 766 对另计。3 科 8 种仍封存。三次串行 CUDA 日志 681.32 秒。10 阶段成功，另有两份失败回执。route 已落盘后用错原题比较列，reconcile 误用被覆盖的 V。均保留，勿重跑。只用 [baseline](tests/gpt5/result/p4545/baseline/local/report.json) 交叉核准后的原件，5,808 行共同 15 列、自然 hs12 全等，2,996 旧行两端与 P4542 全同，bypass 再检全部 F/W。项目根 .venv 的 python -B -X utf8 -u tests/gpt5/p4545_audit.py，PYTHONPATH 含 tests/gpt5 和根。复算 3,408 项 R、1,872 项损伤、40 项跨名预测，同机两次 SHA-256 48405074efa4abf1a871c1bddf68e8e6ebc383025426ac33e1f6086c05830d11。MEMO 文件数按写入 final.json 前计，含这份 2,999 字节的清单共 58 件 745,975,098 字节。D 盘余约 21.5 GiB，先核新增峰值和 20 GiB 保留线。

**[名末读前文](tests/gpt5/result/p4545/effects/local/effects.csv)。** 下列主表 382 对同末片异色俗名，原生分数，斜线依次物名先、部位先。W 在 B4–11 令名末接收对方名称前文 K、V，再仅通过 B28/H6、B30/H5 两条 V 传给回答位置。以 W 为目标，只让前 32 个头变化 R=.672/.630，胜幅度 .439/.445，补集 .399/.408 仍有作用，未过严格集中门。首位 B11/H33 单独 .003/−.006。只换 V 为 .722/.703，K 为 .252/.266，固定 MLP 为 .134/.147。按开发名单每块只开放 256 个单元 .276/.259，未胜幅度。同色组前 32 误伤 11/212、6/148。[跨名预测](tests/gpt5/result/p4545/cross/local/cross.csv)的 W 同俗名换序 .832/.835，学名与俗名互推近零，未胜同色错配。

**[回答位置直接读物名](tests/gpt5/result/p4545/tail/local/scores.csv)。** 此处目标改成自然换物种的分数变化，看 donor 列。固定回答位置到 hs[12]，B12–39 指定来源，后续查询动态重算。W 仅 .160/.136，同一重建名末开放全部 K、V 为 .396/.327，除双头 V 仍 .328/.271。每层用自然名末 .504/.418，改为完整物名 .949/.960，之前所有位置 .997/.997。[整名比名末](tests/gpt5/result/p4545/tail/local/effects.csv)多 .446/.542，区间均离零。整名逐层借真实供方状态，仅定位可用路径。原本双方都答对 8/382、0/382 对，同色双方原对的 69/61 对中整名仍伤 6/1 对。[整名和自然分数的跨名预测](tests/gpt5/result/p4545/tail/local/transfer.csv)均无稳定正增益。未验证独立于词形的绑定或持久精准改色。

**下一步。** 先复用 route/local 的 hs12.npy、path.npz 与 bypass/local 的 final.npz。三格已有原题、自然名末、自然整名。补单独读物名前段，按整名−前段−名末+原题算交互，分开首差片、其他差异片和相同片，分别阻断、恢复 K/V。把有因果增量的位置追到嵌入、B0、浅中层 V/O 和门控写入。检验仅凭输入与浅层能否在留科上预测，停给双头路径加坐标。补可靠双名自然答对和同色近邻，继续分列模型偏好与事实。长期规则未变。

## 109. P4546 上下文如何改变读取优先级 [2026-12-20 10:29]

**[GPT5 理论审查和方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L9136)。** 只读旧报告、原件、程序与公开论文。无新模型测试、旧指标重算、中心操作或长期范围变更。泛化递归描述共同结构跨分支复用。下一项要检验在多个候选并存时，当前目标怎样改变实际读取。理解已给定的段落目标、逐步重读、依赖已输出文字和规划未来内容各自取证。独立长文生成、推理等测试继续暂停。

**复用。** [P4499](research/gpt5/docs/AGI_GPT5_MEMO.md#L6248) 的 [field](tests/gpt5/result/p4499/field/local/cases.csv)、[route](tests/gpt5/result/p4499/route/local/cases.csv)、[causal](tests/gpt5/result/p4499/causal/local/cases.csv) 可回看 sandhill amaranth 的 profile.main.305。问花相对问果，两个头给物名的总量变化方向相反。查询对局部交换双差的投影不能当成对完整换值的解释。旧组果色无独立真值。[P4513](research/gpt5/docs/AGI_GPT5_MEMO.md#L7174) 共有部位效应与跨名个体效应要分开。P4545 原件按第 108 节恢复。

**下一步只做颜色。** 先核可核实的同物异色部位或同部位双物种，单独点名均答对再测选择，答错、同色和无真值另报。将当前栏目指定部位与最近索引末项花/果交叉成四格，题尾固定，再镜像要求以索引为准。预报冲突两向的颜色分差和定向干预，控制距离、词频、位置、同色近邻、异名和留科。固定内容换选择、固定选择换内容，分开原文重读和中间位置传递，检查旁路后做救援。复用 P4545 三格时只补相同题面的物名前段单独传递，新题另核行为与功效。证据若仅支持目标保持，停在此结论。尚未运行，保留封存。

## 110. P4547 首块 V/O 的奇异谱与上下文选择 [2026-12-20 10:37]

**[GPT5 理论审查与检验方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L9189)。** 本轮只核原件、定义与论文，没有新实验、中心操作或长期规则变更。复用 [公式](tests/gpt5/p4543_formula.py)、[原谱](tests/gpt5/result/p4543/formula/local/summary.json)、[坐标](tests/gpt5/result/p4543/formula/local/coordinates.csv)。484 只表示固定 B0 近似 M=LR₀ 的 90% 平方奇异值和。map.npz 含 left、bias、singular、keys，缺 R₀ 和输入右奇异向量。766 个词元 ID 与 766 个开发对分开。莎草位置 22 最大归一化输入贡献 .00826，V 坐标 .03318。静态投影弱、局部干预可重建、叠加和相对编码是不同命题。

**下一步。** 用原权重与 rank/local/fixed.npz 在 CPU 重建两因子，薄 QR 后做小矩阵 SVD。比较 210、484、639、全秩和随机，在同一基点预测单元名单和写入幅度，按首差与后片分开。replay/local/units.npz 可核前 256，缺表外真值不补零。[P4544](tests/gpt5/result/p4544/accuracy/local/effects.csv) 提供近前片整块与错配 K 强基线。先测有符号预测，再分开 V、QK 与残差的阻断救援，接第 109 节目标和近词冲突。按科隔离别名与共享物种，旧 4,308 对已见。两物种减组内均值后残差必反向，独立参照不足只做配对差。同色以身份可分和误伤小验收。未证明颜色地址、百万容量或安全编辑。

## 111. 项目核心研究思路 · 有限参数如何支持组合 [2026-12-20 10:45]

**一、词嵌入的叠加编码与相对编码。** 以“苹果相对梨、水果、食物、物体”为例，研究模型怎样按语义复用共同结构并保留个体差异。检验共享结构能否以更少自由度、更低干扰预报新物体、异名与颜色。先定义需要保留的行为、预算和保护条件，在相同数据和代价下比较误差，检验是否接近可证明的界或最佳已测方案。任意均值分解、坐标分散和谱集中都不能单独证明语义复用或最优性。

**二、上下文选择、优先级和动态门控机制。** 追踪词片、前文与目标如何经 QK 选择、V/O 写入、残差和门控乘积形成实际响应。用冲突条件、提前预测、阻断和救援检验哪些信息被调用、哪些受抑制，以及同一组参数怎样随上下文改变有效作用。

两条主线在同一个问题上汇合。苹果和梨可以共用颜色表达，但要能识别当前说的是哪一个、哪个部位，以及能否只改其中一条颜色事实。两条思路均为可证伪的核心假设，第一阶段仍只用未明示答案的颜色读取和精准改色检验。

## 112. P4548 词嵌入经首块内容通路进入门控和颜色读出 [2026-12-20 11:05]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9245) · [主清单](tests/gpt5/result/p4548/final.json) · [同物种配对补充](tests/gpt5/result/p4548/paired/local/index.json)。** [第 111 节](#L1418)两条主线的首次联合检验。Qwen3-14B BF16 英文花色旧题，开发 25 科 766 对。评估 426 种，俗名异色 382 对、同色 276 对，学名 56 对、35 对，两问序双向共 2,996 行，排除补齐。3 科 8 种仍封存。仅离线，未连中心、登记或归档，未编辑。24 条件单次 CUDA 253.78 秒，主清单 SHA-256 6deefb20ef6490776ce04995a2405cc1cfb8826ded40869f754985c5bc484e8c。另存事后配对索引 3ac45aa834ac5d451e02d0a9c174d5ecc9851626a85ae0e5af2cea723fdc7c6d。项目根 .venv 的 python -B -X utf8 -u 依次用 [tests/gpt5/p4548_audit.py](tests/gpt5/p4548_audit.py) 和 [tests/gpt5/paired_p4548.py](tests/gpt5/paired_p4548.py) verify 复核，前者不用参数。主表同机复算恢复 768、损伤 768、几何 320、单元 1,728 项。D 盘余约 21.2 GiB，注意 20 GiB 保留线。不要重采已有条件。

**[输入方向](tests/gpt5/result/p4548/basis/local/summary.json)。** B0 固定 V/O 映射的 1024 维右基已存 basis/local/basis.npz。对主组变化片，484 维保留归一化输入差能量 .2545，固定写入 .9305，行空间随机 .5481。开发输出拟合整体 .9433，两个变化词片均未出现在开发变化集时降至 .8811，固定谱 .9352。主组只有 470 种变化词片，事后 484 维足以无损拟合本组输出。[秩界](tests/gpt5/result/p4548/geometry/local/bound.csv)不能证明语义编码近最优，也不能说剩余方向整网不可读。

**[首块单元预测](tests/gpt5/result/p4548/gate/local/gates.csv)。** 莎草 1010 接受 4458 前段，相同片 274 的固定预测为零。保留题干、自身与紧前名称片，前文 484 命中 149/256。第三片起且在首差之后仍变化的较难位置每问序 340 处，物名先的固定 484、固定全秩、前文 484、前文换键分别命中 .351、.368、.711、.626。以下斜线依次物名先、部位先。把预测的 256 项注入 P，以 F 为基准恢复 W 的原生颜色分数，固定 484 为 .547/.559，前文 484 为 .836/.834，换前键 .850/.847。固定低秩未过全秩近似联合门。正确前键只在局部有稳定优势，末端未胜换键。诊断优先查有符号幅度及前文遗漏。

**[直接 V 阻断和救援](tests/gpt5/result/p4548/scores/local/scores.csv)。** F 为原题，W 沿 B4–11 名末与 B28/H6、B30/H5 的 V 传播换名前段，P 保持供方残差、QK，B0 V 改回受方。以 P 为基准直接恢复 484 维投影对应的 V 增量，俗名主组原生 R_P=.923/.918，补集 .105/.021，随机 .604/.603，等幅错位 .145/.074，末端 FP32 也通过路径标准。R 为相对平方误差改善。异色指向供方的增益区间含零，[同色正确方向损失](tests/gpt5/result/p4548/scores/local/harm.csv) 10/212、6/148。持久修改和事实定位均未过门。joint/local/intervene.npz 留各条件 V、分数与分层统计，units.npz 留关键单元名单和量值，hs12.npy 与 h40.npy 仅有 V210 额外一列。

**[下一步从 52 对同物种开始](tests/gpt5/result/p4548/paired/local/scale.csv)。** 这 13 属 8 科中，俗名和学名在双头 V 均恢复约 .99，原生颜色 R_P 为 .908/.893 对 .502/.542。学名信号长度较小，末端 FP32 可缩小差距。V484−P 对同物种对跨名 W−P 的方向余弦区间均含零。先在两头到分数之间分离绝对信号、读出精度、词形和未解释误差。再让前文内容、键、查询、残差及门控两因子分别阻断和恢复，在目标可见后测优先级。独立参考原型与打乱层级、词形和固定谱比相同预算下的跨名预测与保护损伤。只恢复受限 W 时停止把该路径解释为颜色事实地址。保留可逆干预，最终验收依第 17 条。[阶段方案与停做条件](research/gpt5/docs/AGI_GPT5_MEMO.md#L9335)。

## 113. P4549 跨名身份、双候选点名和选择性阻断 [2026-12-20 11:34]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9350) · [主清单](tests/gpt5/result/p4549/final.json) · [单查询补充](tests/gpt5/result/p4549/lookup/local/index.json)。** 按第 111 节用隐式花色研究两条主线。Qwen3-14B BF16，开发 144 对，其他 29 科 69 属 475 种 726 对。旧物种、新双候选题，3 科 8 种仍封存。离线，未查中心、登记或归档，无持久编辑。两轮串行 CUDA 共 359.11 秒，后处理和单名场复用 CPU。主清单 SHA-256 56a53d897d5a5191d38b09c008720fbe9425d7794e6869e315428b949e89151b，补充 aa678e20875ce5f5883b773c38caa8f29408460b4bcd9450398ddb7a4bf9a7dd。项目根 .venv 的 python -B -X utf8 -u 运行 [tests/gpt5/p4549_audit.py](tests/gpt5/p4549_audit.py)，另跑 [tests/gpt5/lookup_p4549.py](tests/gpt5/lookup_p4549.py) verify。主清单两次同机复核 1,212 项。只用 roster、discover、freeze、test、scored、contrast、isolated 及补充 lookup。material、solo、single、measure 失败，results 全词表命中数误广播，已替换，切勿引用。D 盘约余 21.03 GiB，重核新增峰值与运行器 1,096 MiB 预留，保留线 20 GiB。

**[独立出现时的跨名相对信息](tests/gpt5/result/p4549/isolated/local/trajectory.csv)。** 对同属两物种，分别用两种名称计算单位表示差，问两差余弦是否为正。完整物名均值在输入、hs[12]、hs[20] 为 .678、.836、.847，仅末片 .509、.610、.548。开发所选末片 hs[24] .552 未过门。同色且无共同三字母的 164 对，整段 hs[20] .812。整段均值是外部读法。以下斜线均为别名找学名、学名找别名，别名含部分历史学名。[只给一个查询名](tests/gpt5/result/p4549/lookup/local/lookup.csv)，同属候选最多 56 种，开发集分问序去中心，首位命中等属权随机 .317，整段嵌入 .399/.389，hs[12] .580/.561，hs[20] .593/.540。widefruit sedge 在 56 个学名中排名从 45 到第 6，仍错。不能把四格配对命中当作单题识别或百万级事实地址。

**[点名与双候选](tests/gpt5/result/p4549/scored/local/selection.csv)。** 列表顺序与点名交叉，冻结[浅中八头](tests/gpt5/result/p4549/freeze/local/heads.csv)集中于 B17、19、21、22 的目标名末。按四题的候选注意力对数比交互，同色组配对方向 .761/.767，仅第一方向稳定胜同层对照。后段组 .829/.820，均胜对照。浅中组全体逐题只得 .543/.627，四题均选对 .013/.138。[平方分解](tests/gpt5/result/p4549/contrast/local/factor.csv)显示第一方向固定槽位偏好占 .846，第二方向光是列表换序相关项就占 .559。不能把头数或匹配方向解释为调用了正确花色。

**[因果边界](tests/gpt5/result/p4549/scored/local/causal.csv)。** 128 对保持两候选注意总量与段内分配，仅消掉随点名变化的候选间比例。异色两向的原生颜色差投影减少 .0036/.0099，扣同层对照均跨零。413 对异色八题全答对 0 对，单名两株两问序都对仅 2/4 对，无法验证正确取色的必要性。两种莎草的例子在 scored/local/cases.json 的 i=54。目标名本身可直接触发取色。下一步优先分别阻断列表内容和目标直读，再做联合恢复。用整段词片的真实 K/V 提前预测上下文选择，控制位置、别名、长度、同色及邻居竞争。先校准单名有可靠正确答案的独立物种对。保持可逆干预，持久精准编辑另按第 17 条。[详细计划](research/gpt5/docs/AGI_GPT5_MEMO.md#L9424)。

## 114. P4550 跨名定位与点名词片内部读取 [2026-12-20 11:55]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9441) · [主清单](tests/gpt5/result/p4550/final.json) · [配对补充](tests/gpt5/result/p4550/contrast/local/index.json)。** 按第 111 节两条主线继续做隐式花色。Qwen3-14B BF16。用户要求跳过中心，全离线，无查重、登记、上传和归档，无参数编辑。旧题复用，另加新干预、序号题及单名校准，3 科 8 种保留。主清单 SHA-256 fc2a46afa61002c5b8e4b41a935869a70b63db204ac6271e12038fd14c6b078f，事后补充 538d22c15c8290d0bc6642f7b010712798c39b605d91874d0c98865991d61831。项目 .venv 的 python -B -X utf8 -u 运行 [tests/gpt5/verify_p4550.py](tests/gpt5/verify_p4550.py) 无参数，含 CSV 缺测空字段适配。直接执行 color verify 会误报 None。主审计 3,050 项同机通过，696 条旧题 15 列完全一致。CUDA 一次 427.70 秒，D 盘余约 20.80 GiB，重核峰值和 20 GiB 保留线。

**[跨名定位](tests/gpt5/result/p4550/identity/local/identity.csv)和[物种清单](tests/gpt5/result/p4550/link/local/species.json)。** 475 种在已知同属字典中逐个检索，名称双向、两问序交叉共八次唯一第一，完整物名均值在输入、hs[12]、hs[20] 为 49、157、134 种。后两层同时通过 124 种，仅末片 7，去末片 118，同属低频词片加权 161。后者需已知字典，去三字母重合后优势区间含零。124 种中 20 种原单名四问花色全对。244 对恰一株稳定的同属对内，未见双向选中或答色优势。[单名代理](tests/gpt5/result/p4550/predict/local/predict.csv)用真实 QK 权重及位置，整段 hs[20] 对列表交互的误差恢复 .237/.290，符号不稳定胜“总猜配对正确”。不能当已知身份地址。

**[切断点名内部互读](tests/gpt5/result/p4550/attention/local/attention.csv)。** 复用八头。80 对同属主组，别名找学名／学名找别名的配对方向正确 .784/.750，逐题仅 .545/.614。全层切后片读前片降至 .526/.522，等边数前文对照 .767/.733。仅切 B0–11 时[两物颜色分数差的重现度 R](tests/gpt5/result/p4550/color/local/routes.csv) 为 .022/−.373，仅切 B12–23 为 .831/.532，前文对照 .957/.921。R 衡量原生分数差，0 相当于预测无差。早段破坏更大。第一方向切中段使配对降到 .500，第二方向仍 .716。不能共称一个取色机制。早段切断使同色近邻 320 题中 80 题改答。

**[取色校准](tests/gpt5/result/p4550/contrast/local/assay.csv)。** 40 对同属异色两方向各自四问全对均 0 对，另 6 对原本单问两株可靠的同属异色也未达标。富集跨属 16 对原生 90/128，切前段 62、切中段 88、前文对照 89、遮掉列表区段 86、逐层交换目标名 V 38、换 K 77。First/Second 取代物名后 60 题正确。第 89 对红白花遮掉列表仍八题全对，第 86 对莎草仍全绿。全程局部干预，不推出普适地址、百万容量或持久编辑。样本文件 [inputs.json](tests/gpt5/result/p4550/sample/local/inputs.json)，新题未存全层 K/V，需按需补采。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9509)。** 先校准能真正分辨两株的单名、异名和依赖列表的自然指称。利用两种读法交集 115、加权新增 46、均值独有 9 作开发分组。在前段细分层窗，按同属区分度选词片，切断后分别恢复原名、同物异名、同色近邻的 V、K 与后继 MLP 写入，匹配位置和注意总量。逐项查身份、注意选择、参考色和保护损伤。保留可逆干预，持久修改按第 17 条。

## 115. P4551 早段词片互读、跨名救援及上下文选择 [2026-12-20 12:15]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9525) · [主清单](tests/gpt5/result/p4551/final.json) · [复核](tests/gpt5/p4551_audit.py)。** 沿第 111 节两条思路。Qwen3-14B BF16，按用户要求全程离线，无中心查重、登记、归档、权重编辑。复用 P4550 已见 103 对，补 48 对等长，合计 151 对 234 种，保留 3 科 8 种。两次串行 CUDA 640.31 秒，清单 SHA-256 272af61a5c05836949771f60885bbe67c6a382daee277bbedbf484d3abd1ab89。项目 .venv 的 python -B -X utf8 -u 运行 tests/gpt5/p4551_audit.py，无参数。3,347 项同机重算两次一致。原 [native](tests/gpt5/result/p4551/native/local/index.json) 的 dose 在 W/Y 第 0、1 列误记同物供体来源，改读 [dose.npz](tests/gpt5/result/p4551/dose/local/dose.npz) 的 corrected，实际作用和分数不变。D 盘余约 20.53 GiB，保留 20 GiB 后约 547 MiB，重核新增峰值。

**[相同末片](tests/gpt5/result/p4551/terminal/local/terminal.csv)。** 主组 80 对中 72 对别名同末片同位置。hs[12] 均可数值区分，全切 B0–11 名称内部互读后逐位相同，属结构对照。两物差向量跨单名与列表余弦 .847，跨学名和别名仅 .015，方向正 .718，同色 36 对方向正 .583、区间含 .5。独立 234 种双向唯一首位从输入 39 到 hs[12] 的 67，切后 39。首块固定 484 方向在 475 种上未稳定胜随机投影。[原生供体和末片](tests/gpt5/result/p4551/native/local/field.npz)可复算，未存逐层全部状态。

**[分层救援](tests/gpt5/result/p4551/measure/local/color.csv)。** 别名查学名／学名查别名。以 B0–11 全切损伤为分母，G=1 完全恢复，0 与全切误差相同，负为更差。仅切 B0–3 的两物颜色分数差 G=−.013/.042。全切同时逐块恢复目标名 MLP 输出 .890/.867，恢复本题 hs[12] .949/.957。B12–23 恢复 K、V、KV 各为 −.019/−.044、.182/.150、.270/.316。跨单名输入取 h12 正常减切断，原名同物 .721/.779，异名同物 −.132/−.825，虽胜错误供体，未达跨名救援门。正确答色另验，同属异色 40 对八问全对仍 0，完整序号指称只在跨属校准组见改善。

**[列表形式交互](tests/gpt5/result/p4551/trials/local/crossover.csv)。** 异名供体恰好与原列表同形，可使八头配对方向 1.000/.940，但 D 的恢复分大幅为负。追加试验仅改列表为点名所用形式，58 对等长组的异名正确减错物 D 从 1.380/.790 降至 .212/.112，原名优势由 .079/.205 升至 .551/1.532。等长同色 29 对同向，匹配对照头也受影响。无列表时主组异名 G=−.068/−2.002。不能把相对选择胜出或单题分数改善当成跨名属性调用。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9589)。** 围绕 72 对共同末片逐块检验 B0、B1、B2、B3，按早于目标的词片区分度和实际注意质量匹配，分别救援指定头 O、门控和 MLP 写入。三种名称形式尽可能独立，保留单名、同色近邻、同物其他部位及错物保护。不要重复整段消融或在本批调剂量后称确认。保持第一阶段只做颜色，持久编辑依第 17 条单独验收。

## 116. P4552 首四块中哪些头读取了名字，三种名称能否取回同一物 [2026-12-20 12:36]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9605) · [主清单](tests/gpt5/result/p4552/final.json) · [同机核对](tests/gpt5/p4552_audit.py)。** 延用第 111 节两条思路，AGENTS 第 17、18 条不变。Qwen3-14B BF16，用户指定离线，无中心查重、登记、上传或归档，不改权重。三次串行 CUDA 共 787.63 秒，峰值 12,546.8 MiB。项目 .venv 用 python -B -X utf8 -u 运行 tests/gpt5/p4552_audit.py，无参数。8,190 项两次一致，清单 SHA-256 adc85509f103a5888d29e333c150095d36aee9c8b8c6920b50176951fe583d4b。D 盘余 20.39 GiB，超过保留线约 399 MiB，下轮重核。原材料已见，非新盲测。

**[共同末片与门](tests/gpt5/result/p4552/measure/local/effect.csv)。** P4551 中 97 对复用，主报 72 对同属、俗名同末片。每个方向按两种列表顺序平均后取两物的 11 色中心化分差。G=1−相对正常的平方误差/全切误差，先属内平均再属间等权。方向为俗名点名／学名点名。对 B0–3 全切，单切 B0 最重 G=.608/.587，合切 B0、B1 为 .072/−.057。同色学名方向 B0 与 B1 未分开。全切下复原门分支 .591/.475，up 为 .079/.037，整 MLP 为 .791/.679，每块预选 256 单元仅 .073/.054。B0 仅在共同末片换前段 KV 可逐位得到对方末片，最终 G 仍 .963。不可当整名互换。

**[选头](tests/gpt5/result/p4552/measure/local/control.csv) · [定头对照](tests/gpt5/result/p4552/routes/local/contrast.csv) · [原分差](tests/gpt5/result/p4552/routes/local/effect.csv)。** 独立分科开发 144 对，B0 选 14/10/18/37，B1 选 4/2/23/28，B2 选 19/16/28/15，B3 选 7/6/5/29。仅让它们保留名内对前面词片的读取，其余边照常，全程自行计算 G=.821/.649，同色 36 对 .814/.769。只关它们对应边 −.030/.015，只关对照 .938/.892。最近对照注意质量最大差 .316，另在同一批头内检验。移植正常头输出 .816/.716，固定权重分配换错物前片 V 后 .041/.234，保留前片总注意量但均分 .355/.173。位置选择和内容均有因果作用。自然与只开候选时两株莎草八题全绿，36 对同属异色八题全对均为 0。复原原模型的偏差也能得到高 G。

**[三名置换](tests/gpt5/result/p4552/null/local/conditional.csv) · [第三名列表](tests/gpt5/result/p4552/transfer/local/effect.csv)。** 144 种同属有竞争者，现行学名、历史名和俗名六个方向四组问法在 hs[12]、hs[20] 均唯一第一的 8 种，固定学名只乱排属内俗名期望 3.29，探索性 p=.0012。8 种全保留种加词，更换的 96 种严格通过 0。另有同色且更换种加词 6/63 达到两学名各自与俗名双向匹配的弱条件，需新样本核实。24 对固定俗名列表与两学名词片无交集，17 对同色。此处改用 B0–11 全切分母，顺序为现行名／历史名受体。独立单名 hs[12] 正常减切断作供体，原名 G=.811/.881，异名同物 −2.331/.123，无列表时异名 −3.231/−.082。暂不支持跨名整段移植。两学名仍可能共享词片。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9650)。** 从 B0/B1 的具体位置对入手，比较实际注意分配、均分和距离，预测删边后 gate 与 up 的逐单元变化。先开发科冻结，再到新科、换种加词和三名称可靠的异色及同色组检验，控制词形、能量、目标名不变时的列表变化和无列表条件。不要重做整段屏蔽或用已见材料确认调参。不把原模型错色的恢复当作个体存储、容量或持久编辑验收。

## 117. P4553 单元名单跟随名称，跨名身份仍待定位 [2026-12-20 12:58]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L9663) · [主清单](tests/gpt5/result/p4553/final.json) · [同机审计](tests/gpt5/p4553_audit.py)。** 沿用 AGENTS 第 17、18 条，仅隐式花色。按用户要求离线，未查重中心、登记、归档或编辑权重。Qwen3-14B BF16，四轮串行 CUDA 共 672.96 秒，峰值 9,194.8 MiB。项目 .venv 用 python -B -X utf8 -u 运行 tests/gpt5/p4553_audit.py，不加参数。8 个 CPU 阶段复算通过，另算 1,651 项两次一致。清单 SHA-256 36a1fbb2a1c711622ef16797233845838b9e521af3be34e35a0bb1fecbe5d5fb。D 盘余约 20.32 GiB，高于保留线约 332 MiB，后续重核。

**[首两块预测](tests/gpt5/result/p4553/measure/local/forecast.csv)与[因果救援](tests/gpt5/result/p4553/measure/local/comparison.csv)。** P4552 冻结的 B0/B1 各 4 头，关点名内前序读取。128 对 179 种 21 科，异色同色各 64 对。每块 3,660 个非首片位置，按各边的注意写入增量、RMS 与门控一阶导数预测变化最大的 256 单元。现行名列表命中 B0 .781、B1 .825，按 down 列范数加权的局部能量覆盖 .692/.968。用预测名单恢复各位置真乘积后，颜色分差 G 为现行名列表 .815、历史名列表 .851，固定名单 .467/.541，紧邻基线 .809/.842。相比紧邻未稳定占优。G 分母仅为本轮切点名造成的两物分差平方误差。看[第 177 对](tests/gpt5/result/p4553/measure/local/cases.csv)的 original 字段，切断令一题白转蓝，恢复后变回白。还没验证仅靠预测幅度救援。

**[同一物体的不同名字](tests/gpt5/result/p4553/relative/local/relative.csv)。** [材料](tests/gpt5/result/p4553/material/local/roster.json)按 USDA 同码重建 561 种三名，评估科有同属竞争者的 268 种。换种加词 213 种 hs[12] 与 hs[20] 同时通过全部名称、问法的唯一首位原始 2 种，按属内居中 21 种。严格去掉种加词之间、俗名和学名之间共有的连续三个字母后，107 种居中通过 2，随机期望 2.25，均在输入已过且仅两候选。至少四候选 73 种通过 0。[单元重合](tests/gpt5/result/p4553/overlap/local/overlap.csv)看 oracle，同俗名换列表 .889/.904，同物俗名对学名 .105/.098，错物 .103/.098。局部单元重合不足以认定个体身份。

**[换列表](tests/gpt5/result/p4553/signal/local/joint.csv)与[反事实预测](tests/gpt5/result/p4553/score/local/scores.csv)。** 428 对双变词，固定俗名点名，现行／历史学名列表 D 方向正确率 .664/.653，同色未过门。234 对异色仅 3 对八题均答对。单名 hs[20] 差向量内积预测 D 换列表变化方向 .790，严格去词形后 .653 且区间含 .5。128 对独立提取 Q/K 后按真实位置重组，切点名对 D 的变化方向命中 .632/.688。只把中层八头在两目标下的候选份额改为双方平均，G 仍 .995/.996。注意分配是局部读数，不足以锁定决定取色的路径。仅 16 对来自相对上轮主试验新科，非全新盲测。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9711)。** 先复用已存各层单名 Gram 和逐臂数据，区分距离效应、内容及门控非线性。下一轮验证不借原乘积的幅度预测及后续题干、候选 V/O 读取。优先补至少四候选、词干差大、异色可答且能被破坏和救回的实体。停做单纯末片八头平均与整段移植。容量及重载后同色双向单事实编辑仍未验收。

## 118. P4554 俗名读出可交换，跨名称身份只有局部线索 [2026-12-20 13:25]

**[GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L9728) · [主清单](tests/gpt5/result/p4554/final.json) · [后补对照](tests/gpt5/result/p4554/contrast/local/index.json)。** 沿 AGENTS 第 17、18 条，只做隐式花色。本轮用户指定离线，无中心查重、登记、归档、凭据或权重写入。Qwen3-14B BF16，P4553 已见材料。四次串行 CUDA 含一次失败约 998 秒，峰值 8,138 MiB。项目 .venv 的 python -B -X utf8 -u tests/gpt5/p4554_audit.py 两次同机 2,301 项一致。补充脚本 tests/gpt5/contrast_p4554.py verify 单独复核。单名原始读出批量必须按 8 行重现，宽批 72 行自然组有 3 个分数不一致。suffix、alias 为失败回执，正确产物在 isolated、controls。D 盘仅高于保留线约 281 MiB，后续复核空间。

**[首两块门控](tests/gpt5/result/p4554/dose/local/loss.csv)。** 128 对、1,024 题。利用受损状态、QKV 与权重算非线性补偿，逐位置只补 256 项，无正常乘积作供体。分差 G 现行／历史列表 .821/.852，紧邻 .723/.772。事后删去同一 MURI2 的两对，领先缩至 .058/.039。44 道切坏题救回 42，紧邻救回 44，各多伤 1 题。局部重算和预测未见行为分开记账。

**[三名检索](tests/gpt5/result/p4554/rank/local/many.csv)与[反例](tests/gpt5/result/p4554/controls/local/dumu.csv)。** 严格筛词且同属至少四选一 73 种，外部居中后俗名查两学名平均首位率，嵌入 .175、整名 hs[20] .286。可交换面板同色置换未过门。DUMU 在 hs[12,16,20] 俗名与双学名各 16/16，hs[20] 未居中 9/16，去掉 DUCA4 后 15/16，两学名互认 4/8，花色仅 1/6。不能当稳定地址。只允许[后续题干](tests/gpt5/result/p4554/windows/local/window.csv)在 B0–19 看物名，1,608 题全选白；只开 B20–39 答对 540，正常 583。物名自身一直完整计算。严格 109 对俗名分差 G 分别 .156/.856。勿把分段当固定层界。

**[逐头交换](tests/gpt5/result/p4554/paths/local/cases.csv)与[共同偏移](tests/gpt5/result/p4554/contrast/local/contrast.csv)。** 第 177 对原白/红，互换俗名给题干的写入后红/白，去掉该写入白/白。按两种列表下的 11 色分数是否均更近对方，换俗名 125/128，换列表写入 2/128，只换候选份额 0/128。两答原本异色的 103 组真正双向翻转分别 71、8、0。关列表造成的变化约 94% 是共同分量，仍影响首选。固定俗名、改变列表不等于换名点名。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9785)。** 先复用单名结果扣除白色默认，补未见科可答异色与同色对照。固定列表换点名方式，按读者窗口、头、写入总量和内容比较等剂量同物异名救援与同属同色错物，提前预测新问法，停止只扫 color 词位、重复整体交换。未验收百万容量和重载后同色双向编辑。

## 119. P4555 跨名称可配对，颜色调用和答对仍可分离 [2026-12-20 13:52]

**[GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L9801) · [主清单](tests/gpt5/result/p4555/final.json) · [后补稳健性](tests/gpt5/result/p4555/robust/local/index.json) · [候选回执](tests/gpt5/result/p4555/candidates/local/index.json)。** 对读 AGENTS 第 15–18 条，长期范围不变。按本次授权离线跳过中心查重与归档，无凭据或权重写入。Qwen3-14B BF16，五次串行 CUDA 约 867 秒，峰值 7650 MiB。p4555_audit.py 同机复算 2880 项含 2312 位置检查。后两项分别用 robust_p4555.py 和 candidates_p4555.py verify。D 盘超过保留线仅约 215 MiB。旧植物新提示，未做独立盲测。

**[88 种完整表](tests/gpt5/result/p4555/candidates/local/eligible.csv) · [17 种候选](tests/gpt5/result/p4555/candidates/local/candidates.csv) · [配对检验](tests/gpt5/result/p4555/robust/local/comparison.csv)。** P4549 等长无跨名词片和三字母重合的 289 对，246 种 49 属 21 科。无列表两前缀，整名归一化后比较俗名 A−B 和学名 A−B 余弦符号。属等权二选一，嵌入 .594，hs[12,16,20] .726/.804/.737。事后 hs[16] 每属首对 .816。至少三个对手且两前缀三层全对 17/88，只有 3 种四题颜色全对，8 种全错。CAVE8 对八个近邻嵌入 8/16，hs[16] 16/16，登记黄却总选绿。CATO4 配对和答题均过，CAHY4 配对未过却在 1/4 剂量恢复全部对手的分差。词义与命名规律仍可混杂。严格列表 109 对同等提升未确认。不得按二选一外推多人检索。

**[调用](tests/gpt5/result/p4555/context/local/interactions.csv) · [层段](tests/gpt5/result/p4555/timing/local/joint.csv) · [选头对照](tests/gpt5/result/p4555/sensitivity/local/strata.csv)。** 保持俗名，换背景列表，颜色分数变化只有 .120 为两株区别。把 B12–35 后续七位置从物名读出的写入拉到两株均值，背景与物名交互在原方向投影损失 .860。单独 B0–11/12–19/20–27/28–35 为 .042/.052/.331/.439。只换顺序亦敏感。读者和物名自身分开，两株共同变化不能计为个体。候选头同强度子集阻断影响较大，跨名分辨未胜对照。自写回有两题微小分数偏移，剔除整对复算见 sensitivity。

**[剂量与反配](tests/gpt5/result/p4555/calibrate/local/estimate.csv) · [真实答题](tests/gpt5/result/p4555/calibrate/local/behavior.csv) · [提前预测](tests/gpt5/result/p4555/calibrate/local/prediction.csv)。** 固定背景切换点名，按接收半差范数同物或反向等量恢复。列表与无列表 W=.610/.623，G=−.609/−.692，1/8 和 1/4 剂量总体 G 区间均含零。同属异色全对 0/56 和 0/158。hs[12,20] 符号预测另一前缀的救援胜负胜过嵌入，未稳胜恒选同物。杜绝用还原答错证明已获取正确花色。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9845)。** 冻结前述反例与独立材料。优先在物名位置干预前段和末词片的聚合，同时测配对、B20–27 与 B28–35 题干读取和正确花色。分离 QK 与 V，配名字含义相近的错物、同色近邻和可答异色。停做原组扫剂量和按阻断强度认定身份通道。百万容量和重载后同色双向编辑均未验收。

## 120. P4556 词内聚合、相对配对和分路恢复 [2026-12-20 14:14]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L9852) · [清单](tests/gpt5/result/p4556/final.json)。** 沿用 AGENTS 第 15–18 条，未改长期范围。按用户要求离线跳过中心和归档，未改模型。Qwen3-14B BF16，P4555 的 289 对加历史不同科 67 对，补组全异色且非盲测。共 346 种，两名四前缀。五次串行 CUDA 含一次保存前失败，约 874 秒，峰值 8237 MiB。审计 3559 项同机两次一致。calls、early、split 是失败记录，恢复产物依次看 transfer、replay、pieces。D 盘高于保留线约 185 MiB。

**[早层消融](tests/gpt5/result/p4556/pieces/local/matched.csv)与[写回分解](tests/gpt5/result/p4556/pieces/local/cost.csv)。** hs[16] 原／补组二选一正常 .804/.781，去掉 B0–7 名内回看 .498/.466，只断词内 .483/.523，只断跨词 .776/.752。只断最近前片也很强，词界、距离和剂量仍混杂。只断 B0–1 为 .483/.722，未在补组锁定前两块。hs[8] 将正常与去回看两种轨迹的注意力和 MLP 增量差分别累加，在受损状态只恢复 MLP 差 .776/.764，只恢复注意力差 .530/.507。两者能量差距大，MLP 已含上游注意力，不能断言独立存储。

**[候选明细](tests/gpt5/result/p4556/permutation/local/candidates.csv)与[重配对照](tests/gpt5/result/p4556/permutation/local/control.csv)。** 176/51 种同属至少四选一。直接余弦八向全中 5/3 种，同属同色内部打乱映射 p=.226/.0845。按属和名称形式外部居中后 44/9 种，p≈.00005/.00545。未证明模型执行居中。CAVE8 在 29 选一直接 4/8、居中 8/8，登记黄却总选绿。LIPR 和 SIDI2 是直接检索八向全中且花色也全对的两个候选。核查名称描述同义和颜色先验。

**[读取恢复](tests/gpt5/result/p4556/transfer/local/route.csv)与[排除自写偏差](tests/gpt5/result/p4556/stress/local/sensitivity.csv)。** B0–15 名内切断后，在 B20–35 题干读物名时，分别补正常注意力分配、值、两者，原组分差恢复 .119/.514/.942，补组 .077/.535/.944。只交换前缀 flowers 和 leaves 的位置，分配比值更有效仅学名可靠，俗名区间含零。焦点变化多为共同偏移。自写回有 24/31 题偏移，1 题改首选，剔除相关整对后主判保留。恢复错答不等于答对，异色八题全对仍为 0/158、0/67。

**[下一步](research/gpt5/docs/AGI_GPT5_MEMO.md#L9932)。** 冻结 CAVE8、LIPR、SIDI2、SACA8、TRCE9。先配平词内邻接与跨词邻接，按 B0–7 的 gate、up、down 提前预测自然写回，用等能量错配和原模型救援串到后续读取。补不透明别名、同描述不同物、自然可答异色和新前缀，分离 Q、K、名内份额与名外竞争。停止仅扫末片、用外部居中替代自主寻址。百万容量及重载后同色双向编辑仍未验收。

## 121. P4557 跨名参照、门控递推与查询干预 [2026-12-20 14:42]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L9939) · [清单](tests/gpt5/result/p4557/final.json)。** 对读 AGENTS 第 15–18 条，长期规则未变。用户要求离线跳过中心，未动权重。Qwen3-14B BF16，沿用 P4556 的 346 种、289/67 对，材料已暴露。六次串行 CUDA 共 1175 秒，含一次失败，峰值 8000 MiB。审计 2809 项同机两次一致。cascade 基线不符改看 rolling，feedback、carry 索引失败改看 recovery。D 盘高于 20 GiB 线约 160 MiB。

**[相对匹配](tests/gpt5/result/p4557/same/local/results.csv)和[等距消融](tests/gpt5/result/p4557/bracket/local/contrast.csv)。** 四候选同属同登记色，任一俗名学名间无公共词片及三字母片段，跨前缀换名，外部按属和写法居中且排除所有候选。原组 117 种 8 科，补组 33 种仅 3 科作描述。嵌入 .288/.330，正常 hs[16] .472/.446，断 B0–7 名内回看 .352/.242，递推恢复 .481/.428。词义描述仍混杂，未证明自主居中。词内紧邻完全阻断比跨词紧邻破坏大，移除份额或残差长度配平后二选一优势不稳，收窄 P4556 词界判断。

**[递推](tests/gpt5/p4557_rolling.py)与[分差恢复](tests/gpt5/result/p4557/recovery/local/contrast.csv)。** 每块从上一步估计的名称状态重新算注意力，保留 gate×up 相对受损基线变化最大的 256 个单元，投影后传入下块。最终仅在受损 hs[8] 补八块 MLP 预测增量，不补注意力累计量。B1–7 前 256 覆盖 .804/.804。原组/补组的花色分差平方误差恢复 G 从逐块局部 .036/.049 到递推 .668/.689，按活动挑 .245/.186，冻结注意力输入 .368/.330，不传预测 MLP 增量 .124/.049。实际增量 .781/.818。仍需受损基线和全宽计算。正常 506/1384，递推 505/1384，原本答对的 94 题变错。异色八问全对仍为 0/158 和 0/67。CAVE8 递推与冻结注意力都配对 16/16，相关分差 G 却为 +.653 和 −.448，递推四答绿，登记黄。

**[焦点调用](tests/gpt5/result/p4557/qcheck/local/contrast.csv)。** 位置匹配，交换 flowers 和 leaves，仍只问花色。B20–35 调整物名写向七个后缀位置的贡献，V 固定，在输出投影后配平预定改变量。换 Q 对整前缀变化 G=.233/.236，换 K 为 −.151/−.118。排除自写偏移后补组俗名 Q 减 K 区间 [−.005,.521]。学名中，名内相对分配比总份额更能重现整套注意力干预，俗名未定。与浅层分别取证，整条中介路径待测。

**下一步。** 先校准真实可答异色对、同色近邻和非描述性第三名，跨科及新前缀留出。统一题面，把递推写入与 B20–35 名源读取交叉阻断、救援，加错物种等幅和错位置对照，先追 B5–7 预测误差与 B8–19 转接。停止单独扩大局部 Top-K 和末词片扫描。尚无百万容量或重载后同色双向精确编辑证据。

## 122. P4558 跨名错配和分段读取 [2026-12-20 15:00]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10014) · [清单](tests/gpt5/result/p4558/final.json) · [复核入口](tests/gpt5/verify_p4558.py)。** AGENTS 第 15–18 条长期范围不变。按用户要求离线跳过中心，未改权重。Qwen3-14B，三轮 CUDA 合计 668.77 秒，峰值 9031 MiB。同机复算 4966 项两次一致。specific 汇总失败以 owner 恢复。主清单后补 length，用 verify_p4558.py 一起核验。D 盘高于保留线约 137 MiB。

**[同题双向干预](tests/gpt5/result/p4558/measure/local/paths.csv)。** 346 种、1384 题，在花叶焦点前缀下，B0–7 名内切断 C，逐层预测 256 个变化单元在 hs[8] 补回 R。相对正常，R 的分差恢复 .571/.653。仅把 B20–35 物名向后缀写入从 C 换成 R，复现两轨迹分差 .924/.929，反向 .914/.932。只换 B8–19 正向 .105/.089。换另一前缀的查询 Q 对递推效应的上下文变化恢复 .157/.103，剔除自写偏移后学名稳定，俗名未定。三段效应的分母不同。

**[错配](tests/gpt5/result/p4558/owner/local/results.csv)和[误差分解](tests/gpt5/result/p4558/direction/local/components.csv)。** 396 对同属等长。原组 134 对同色中，按两物和两前缀配平，向 C 补物名写入差。以 R 为目标，同名同物的个体分差 G=.797，同物异名 −.332，异名错物 −.655。真别名未过正恢复和位置对照。目标平方和 92.6% 是共同变化，异名正确与错误对它的恢复 .355/.353。CAVE8 跨前缀配对由 6/16 恢复 16/16，四答白转四答绿，登记黄。几何配对不能充当可编辑证据。

**[历史名](tests/gpt5/result/p4558/names/local/cases.csv)与[长度敏感性](tests/gpt5/result/p4558/length/local/sensitivity.csv)。** 561 种、三个名称、两新问法。正常六题全对 85 种，切 B0–7 仅 7 种，切 B8–15 为 88 种但损失 155 道原正确题。跨新旧十二题全对 63 种。新题同属异色 538 对均未全对。外部科的几何配对未复现稳定损失，匹配长度后仅 8/6 对。先复核 63 种和自然可答异色新材料，再查 B8–19 名称位置的 MLP 与注意力如何接续，改在接收名称自身 Q、K 下预报 V，加入同色错物、错位置和跨科留出。停止直接搬运别名整段差分。百万容量和重载后选择性编辑仍未验收。

## 123. P4559 物名中层写入和跨名检验 [2026-12-20 22:21]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10084) · [主清单](tests/gpt5/result/p4559/final.json) · [补充复核](tests/gpt5/verify_p4559.py)。** AGENTS 第 15–18 条不变，按用户指令离线，未触中心和模型权重。Qwen3-14B 英语隐式花色，三轮 CUDA 763.01 秒，峰值分配 10427.6 MiB。同机主清单 2250 项两次一致，补充 stable 另核 12888 个逐项结果，非独立盲测。保留 hs[8/20] 两轨迹和新题五处名称向量。D 盘高于保留线约 38 GiB。

**[名称内部](tests/gpt5/result/p4559/effects/local/paths.csv)与[接收侧 V](tests/gpt5/result/p4559/valuecheck/local/results.csv)。** 沿用 P4558 的 346 种 1384 题。B8–19 名称位把切断 C 的 MLP 残差增量换为递推补回 R 的增量，物种分差恢复 .807/.815，反向 .832/.854。换注意力正向 −.004/−.014。M 自然改变量更大，须配合下述等幅结果。396 对固定接收者 C 注意力，另一名称的值差按均值、位置或键相似对齐。134 对同色以精确 V 为目标，分差恢复 −.259/−.255/−.223。停止扩大这三种整段搬运。

**[多选](tests/gpt5/result/p4559/identity/local/multi.csv)与[逐物名单](tests/gpt5/result/p4559/stable/local/members.csv)。** P4534 旧四问全对 334 种、P4558 三名十二问全对 63 种，交集 38，共 359 种 1562 个新输入。严格排除与任一候选异名的词片和三字母串重合后 42 种，跨花叶前缀同属同色多选。外部减组均值后随机 .171、嵌入 .140、正常 hs[16] .455、切 B0–7 名内联系 .252，hs[20] 严格门未过。事后交集要求四层位各四次全中，中心化 10 种，原生仅 1 种。十种中切坏的 31 题，29 题真别名和同色错物都能救。等长控制 18/18 都能救。CRNI 对 CROV2 可直接复用。仅真别名能救的 PSRE2 一题有长度混杂。

**[干预](tests/gpt5/result/p4559/readout/local/recovery.csv)与[行为](tests/gpt5/result/p4559/readout/local/behavior.csv)。** 新四问全对 260/334，全词表首词 189/334，新六问 45/63。自然答对的同属异色仅两对，均共享 SAAI 和同尾词。1060 对同色，等幅 M 与 A 恢复分差 .350/−.006。同名前缀正确和互换均答对 811/1336，单测花叶焦点引起的分差变化为 .223/−.015，配对优势 .238 [.140,.352]。别名直接移入中层 M 分差恢复 −1.201。下一步沿 B0–7 到 B8–19 预报单元、拆开共同色偏与个体差异，等幅双向消融救援，用新科、新问法和无共同词根的自然可答异色对确认。不能用外部名单作选择器。百万容量和重载精改仍未验收。

## 124. P4560 浅层切断、双名联合和跨科映射 [2026-12-20 22:52]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10143) · [主清单](tests/gpt5/result/p4560/final.json) · [固定候选复核](tests/gpt5/verify_p4560.py)。** 按用户要求跳过中心，离线，未改权重。AGENTS 第 15–18 条未变。Qwen3-14B 英语隐式花色，四次 CUDA 766.28 秒，峰值 10851.2 MiB。主清单 1408 项同机复算两次一致，fixed 另核。D 盘高于保留线约 35 GiB。可直接复用 early 的 BF16 hs[8/20]、B8–19 末片 17408 单元及四处名称和。P4559 的 .326 为同名，真别名为 −1.201。

**[跨名检索](tests/gpt5/result/p4560/retrieve/local/members.csv)和[单侧干预](tests/gpt5/result/p4560/fixed/local/members.csv)。** 42 种严格组，按科留出，只按训练端均值归一化，原同属同色多选 hs[20] 对随机优势仍跨零。整折候选跨名换焦点 16/16 剩 SABR8、CEGR7。两折合并、其余三折去均值，最多 176 候选，锁定正常候选，SABR8 64/64，切 B0–3 学名查俗名 32→0、俗名查学名 32→32，学名花色白转蓝、俗名仍白。CEGR7 62→0。严格组 hs[16]/[20] 早窗同数前缀对照减早切优势 .151/.147。外部评分、事后选例和重复排名，不能认定模型自主寻址。

**[断边](tests/gpt5/result/p4560/measure/local/behavior.csv)和[早窗键值](tests/gpt5/result/p4560/edgecheck/local/paths.csv)。** 334 种四问全对 F 260，切 B0–3 为 14，切 B4–7 为 244，等数量前缀对照 258/260。83 对八问原全对且双名等长，单切 B0 物种分差受损最大，单切 B2 损失正确题最多。换近邻历史词片 V 比 K 影响大，等幅分名称后不稳，换另一焦点 K/V 基本不能反转前缀效应。B0 H14/H10、B2 H19/H16 仅按能量列为候选。

**[联合与映射](tests/gpt5/result/p4560/transfer/local/paths.csv)及[末片单元](tests/gpt5/result/p4560/selection/local/up_paths.csv)。** 853 对同色，晚段 G 同名 .804、真双名 .470、混入错物 .471。跨科岭映射写入 −.399，未过训练均值。中层同名反前缀 256 名单元重合 .902，真别名 .166，错物 .156，真别名选名单救援不优。停止整段平均和简单线性翻译。下一步先围绕上述物种做单头消融与救援，再拆前缀直达、查询 Q 和后缀读出。补入无共词根的新科可答异色对。先验条件、名单与功效见台账，百万容量与持久编辑未通过。

## 125. P4561 B0 与 B2 注意力头、跨名救援和焦点分路 [2026-12-21 00:21]

**[台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10206) · [清单](tests/gpt5/result/p4561/final.json) · [复算](tests/gpt5/p4561_audit.py)。** AGENTS 第 15–18 条未改。按本轮用户指令离线跳过中心，无权重改动。Qwen3-14B，沿用 334 种 1336 问，只查隐式花色。heads 留有五处名称和，donor 留有最后词片四头输出。effects 与 focus 两个 CPU 汇总失败，读 impact 与 context。按台账命令复用，未独立复现。

**[断边与救援](tests/gpt5/result/p4561/impact/local/rescue.csv) · [等幅比较](tests/gpt5/result/p4561/context/local/dose.csv)。** 在名称内部回看前面的词片时，B0、B2 全头断边使原 260 种 1040 个色表正确答案损失 328。只重开 B0/H14、H10 和 B2/H19、H16，救 283 伤 9，四对照头救 197 伤 43。853 对同色分差联合 G=.839。等幅后 B0 的 G 为 .598 对 .209，B2 为 .511 对 .486，后者差异不稳。优先追 B0，保留 B2 作为比较。

**[跨名匹配](tests/gpt5/result/p4561/identity/local/members.csv) · [末片替换](tests/gpt5/result/p4561/support/local/advantages.csv)。** CRNI 正常、全断和救援为 56→0→32/64，色表为 4→1→4，首词为 4→0→2。CEGR7 为 62→24→64，始终白。60 对严格配对 hs[16/20] .728/.756，未稳胜嵌入。210 种四头末片同名换焦点相似度 .9998，跨名跨焦点二选一 .474。仅末片救援同名胜同属同色错物 .083，换名优势 .011 跨零。停用未经对齐的末片原样替换作身份判据。

**[按接收位置换前缀](tests/gpt5/result/p4561/bridge/local/paths.csv)。** 同名只换花或叶焦点，问题固定问花色。单换 B0 或 B2 的名位前缀 K/V 很弱。全程对换时只给名称位置，向另一焦点靠近的 G=.041，只给名称后的提问位置 .886，双路逐层复现。CRNI 为 −.612/.742。仅分段换提问位置 B0–7、B8–19、B20–39 得 .128/.090/−1.493。中段投影 1.029 但位移能量比 1.967，勿凭投影选层。

**下一步。** 复用 factor 的基线、三个单段和全程，只补三种双段，检查不一致前缀引起的额外误差，按后缀位置追读前缀与读物名的交互。回溯 B0 到 B2 及中层完整名称的写入。先补新科无词根重叠的可答异色与同色保护材料，真异名需双向胜错物。四轮 CUDA 合计 1160.21 秒，2880 项同机复算，百万容量与持久编辑未过。

## 126. P4562 颜色图谱的决策与覆盖缺口 [2026-12-21 00:25]

**[路线复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L10277)。** 仅决策建议，未新跑实验或复算原场，AGENTS 第 17、18 条范围不变。优先用 P4560 early 和 P4561 heads、donor、bridge 画花色图。结构耦合、自然响应和真实干预分开，缺失不填零。Qwen3 的门投影无偏置。B0/H14、H10 是候选。CRNI 与 Crataegus ovata 一起比较，异名不胜同色错物时保留名称相关解释。

**避免重测。** [factor 分支](tests/gpt5/p4561_factor.py)已有 first20Name 与 first20Tail。上节“补三种双段”仅适用于两路同时换。按物名或提问单路分别只缺 B0–7 加 B20–39、B8–19 加 B20–39，优先用提问单路两项辨认跨段交互。先确定会改变哪项判断，再补缺口。观察 [bridge](tests/gpt5/result/p4561/bridge/local/paths.csv) 的单物分数和同色物种分差，不能把焦点恢复率当作知识占比。

**扩展条件。** 先审已有水果和食物材料。按水果、其他食物和非食物分组，控制词形、类别先验、可接受色、部位、位置和可答性，补新科无重合双名、同属异色与同色保护。冻图后预测新题干预并核副作用。暂不扩到尺寸或质量。

## 127. P4563 颜色图谱与跨段干预 [2026-12-21 01:10]

**[本轮台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10301)与[校验清单](tests/gpt5/result/p4563/final.json)。** AGENTS 第 17、18 条不变。按用户要求本轮离线，未查中心、未归档、未改权重。Qwen3-14B 的 498 个面板对象 ID、2648 题，P4455 的 832 题没有真值。历史材料已开封，仅本机自查。重查请用 tests/gpt5/p4563_finish.py verify。保留原始数据约 16.1 GiB，不要为改图重采模型。

**客户端。** 分析研究 → 模型分析 → 颜色知识图谱。源码客户端本机构建已更新，未发安装包。自动读取不可用时选择 tests/gpt5/result/p4563 整个目录。选“西瓜皮与瓤”再切“先问部位”，比较物名末片和提问末位。B12 物名末片单元重叠从 1 到 0.8794，按实际下投影列加权从 1 到 0.8803。后文不可见给出前者的相等，后者仍可能含位置差。共同调用不能认定为存储比例。[参数图](tests/gpt5/result/p4563/client/weighted.png) · [路由](tests/gpt5/result/p4563/client/route.png) · [原生复算](tests/gpt5/p4563_fields.mjs) · [浏览器回执](tests/gpt5/result/p4563/client/smoke.json)。

**已补齐的因果对照。** [路径](tests/gpt5/result/p4563/measure/local/paths.csv)复用 P4561 旧臂，双段均已齐。A=B0–7，B=B8–19，C=B20–39。只在花色提问段换焦点前缀，260 种全程 G 0.8855，BC 0.8562，AC −1.1168。q1–q7 分别单换无一接近整段，勿按单个位置或头的热度替代联合效应。[等幅阻断](tests/gpt5/result/p4563/measure/local/effects.csv)中 B0 H14/10 对花色、鸟的分数位移胜两对照，水果未胜活跃对照。10 题不配平含全部西瓜，不用于等幅判断。[跨名识别](tests/gpt5/result/p4563/audit/local/identity.csv)210 种同属同色错物控制，变焦点后学名找俗名，B0 末片乘积余弦 50.95%，字符基线 60.48%。不是稳定身份地址。

**下一步。** 按新科、无词片共享异名和同属异色建未开封控制，先审可答性和部位等长，再从旧图预测 B8–19 至后续查询的联合影响，做成对阻断及交叉救援。未胜词形、类别、位置及嵌入基线时停止身份解释。保留同色双向保护，暂不扩属性。

## 128. P4564 颜色群体图谱优化方案 [2026-12-21 02:40]

**[方案与边界](research/gpt5/docs/AGI_GPT5_MEMO.md#L10338)。** 对读 AGENTS 第 5、7、12、16–18 条，长期规则未变。仅核对已有记录、展示已有分组结果。未实现新客户端，未重新分析原场，未运行 GPU 或访问中心。P4563 的本机客户端仍为首版。

**优先复用。** [水果与跨名对照](tests/gpt5/result/p4563/measure/local/overlap.csv)、[西瓜逐层记录](tests/gpt5/result/p4563/columns/local/watermelon.csv)、[干预结果](tests/gpt5/result/p4563/measure/local/effects.csv)已在本机。先接入群体读数、A/B/差异联动、单元展开和带适用条件的历史标记。B12 物名位置的 16 种水果有明显语序差，但 210 种花的真异名对同属同色错物重叠优势仅 +0.19 个百分点，逐层区间含零。居中是分析方法，不能直接断言模型执行减均值。不得把跨层同编号当同一单元。

**下一步。** 新增条件组与原生单元的统计包需另做离线分析。按对象、科与查询位置配对，先比词形、位置、类别和嵌入基线。花色仅 4 对同属异色，832 题无真值，优先补缺口。未见科与问法上的联合干预预测及同色保护是升级依据。范围仍只做颜色。

## 129. P4565 群体复用图谱与三维联查 [2026-12-21 03:11]

**[结论与限制](research/gpt5/docs/AGI_GPT5_MEMO.md#L10377)。** 对读 AGENTS 第 5、7、12、16–18 条，未变更长期规则。本轮按用户离线例外执行，不访问或归档至中心。无新模型推理、消融或权重编辑。P4563 的 2,648 题、498 个对象 ID、两位置已有 [15 组图谱](tests/gpt5/result/p4565/README.md)和 [8,445 格逐层统计](tests/gpt5/result/p4565/local/profile.csv)，不再重采。主图与三联对照可按层、头、单元、坐标查询。若未挂载选择本机 p4565 目录，双题另选 p4563。已验本机 Chrome，未验安装包整机或发布。

**复核入口。** [P4565 清单](tests/gpt5/result/p4565/final.json) SHA-256 5e6a1d8897118220a57150dc81c0b443b7bf73895e7f45b2c230aeec0ad88c9f。用项目虚拟环境执行 [p4565_finish.py](tests/gpt5/p4565_finish.py) verify，同时核对旧图谱数据与 prior 中的旧 UI。原 P4563 验证器锁定前端旧版本，直接在新版工作区运行会混用版本。[浏览器回执](tests/gpt5/result/p4565/client/smoke.json)和 [场读取测试](tests/gpt5/p4565_fields.mjs)。旧数据自查，未独立复现。

**值得继续。** [B12 物名位置](tests/gpt5/result/p4565/client/groups.png)水果与等长鸟类的门控乘积重叠差为 +12.30、+6.06 个百分点，提问末位 −0.90、−1.51。先物名时物名末片看不到后续部位。乘积相对门控输入的[同对象增量](tests/gpt5/result/p4565/paired/changes.csv)在物名位置为 +5.38、+2.51。[B12 提问路由](tests/gpt5/result/p4565/client/route.png)中，水果 H3、17、6 对重叠差的贡献为 −12.48、+9.48、+6.73，全头合计 −1.47。等长鸟两问法三头同向，全头合计 +1.70。H17 的[原始注意力](tests/gpt5/result/p4565/mass/route.json)均值差两组都很小。语序与距离混杂，热度、份额和因果作用须分开。

**停做与下一步。** 210 种学名出发的 B12 提问路由换名优势 +1.48 个百分点，33 种严格组 +0.54，区间跨零。按科预测干预没有过门。保留[首次失败](tests/gpt5/result/p4565/predict/scores.json)和[双零缺测试算](tests/gpt5/result/p4565/sensitivity/predict/scores.json)，单片无可回看的物名不能用 1 作为余弦距离。下一步将语序和距离独立配平，在未见对象及问法上检验 H3、17、6 的物名注意力、V/O 写入与后续门控，再做成对阻断、单头和等幅对照、异名与同色错物交叉救援。等距后消失则归为位置依赖。未过身份与副作用检验不声称单条可编辑或百万容量。

## 130. P4566 B12 三头因果检验与逐物体图谱 [2026-12-21 06:01]

**[研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L10422)与[本地数据入口](tests/gpt5/result/p4566/README.md)。** 对读 AGENTS §0.17–18，长期范围未变。用户指定跳过中心，完全离线、无登记上传。复用 P4563 原场、P4560 配对和 P4565 候选。Qwen3-14B 4e0e90ad，tokenizer 336d3a60。3,960 题 × 32 条件原精度，另 2,296 题 × 32 条件事后精度诊断，串行 CUDA 285+167 秒。原对象已见，未改权重。执行 `python -B tests/gpt5/p4566_finish.py verify` 复核 [152 项本地清单](tests/gpt5/result/p4566/final.json) 9d476256bd3b837526ff30c2fa540cbbf3cdf05d7c251ffd7f6d1e39d1c02824，旧前端副本在 prior。后续改版先留本版。前端构建、图谱 lint、56+11 测试、原场脚本和[浏览器实测](tests/gpt5/result/p4566/client/smoke.json)通过，未打包发布。

**[逐物体图谱](tests/gpt5/result/p4566/client/objects.png)。** 「分析研究 → 模型分析 → 颜色知识图谱」可选 498 个编号，分物体或同物换语境，B0–19、物名末片/提问末位、原始响应和 B12 各干预联查。每个原生编号按平方份额的较小值与两边超出量区分青/橙/紫，末片在先物名时看不见后续部位。默认西瓜与猕猴桃 B12 提问路由重叠 58.32%，物名门控乘积 29.57%，6754 同时有共享和增强。16 水果跨问法同名比异物的物名乘积重叠优势从 B0 的 81.9 降至 B19 的 32.0 个百分点，可能含词形。仅用[修正后 40 头复算](tests/gpt5/result/p4566/profiles_checked/owners.csv)，profiles 初版轴错作废。植物还需 P4563 原场。

**[语序和距离](tests/gpt5/result/p4566/measure/factorial.csv)与[三头干预](tests/gpt5/result/p4566/measure/effects.csv)。** 60 个标注对象 960 题原始 11 色首选对 577，另 104 个无标签对象只画响应，334 种植物另算。控制物名距离后先物名减先部位的原始注意力差 H3/H17/H6 为 −0.080/−0.303/+0.059 个百分点，近减远 +0.181/+0.077/−0.014。H6 水果与鸟方向相反。占位字段和部位位置仍影响解释。只阻断 B12 末位到物名分别改答 10/11/10，联合 8、活跃对照 9，三头整头清零 13。原精度部分救援区间含零。固定前缀及 B12 输出投影，[后缀 FP32](tests/gpt5/result/p4566/diagnostic/stats.csv)联合改答 0，H17 恢复 87.78% 的微小分数扰动，等幅未胜活跃对照。210 种同属同色对照双向异名未通过。禁止将此误读为颜色存储点或编辑位。

**停做与下一步。** 不重复同组三头排名与全因子，不把原精度非加性比 4.011 当协同。下一批独立材料控制部位距离和占位字段，拆分 H17 的 QK、V、O，预测 B12 提问末位原生门控与乘积的变化，沿 B13–19 检查传播。现有 [trace](tests/gpt5/result/p4566/measure/propagation.csv) 只有范数，不能从物名峰值推导提问位置中介。保留 H3、H6、同幅活跃、随机及双向同色错物对照。仍只读出模板或词形时，停止把该路径当作个体事实的编辑候选。

## 131. P4567 跨名写入映射 M v2 属内条件化检验（GLM5 线）[2026-12-21 07:20] · [字段误读及结论更正见 §132](#L1644)

**[研究记录](research/glm5/docs/AGI_GLM5_MEMO.md)。** 对读 AGENTS §0.12–18，GLM5 线取号 4567（memo_phase --target glm5）。全程 CPU、零模型前向、零干预、零权重改动，未查中心未上传。复用 P4560 冻结数据：pool20.npy（hs[20] 名称段和，1336×6×5120）与 kernel u/v（1060 同属同色物种对，经 P4559 subjects 表验证 100% 同属同 gold）；物种对齐按 p4560_base.bank() 断言 owner==row//4。判据运行前冻结于 [p4567_mmap_v2.py](tests/glm5/p4567_mmap_v2.py) docstring：留出对残差 top-2 PCA 子空间投影余弦，置换零假设=组内物种标签重排后同管线重算（50 次/属、冻结前 30 对抽样），专控低秩混杂（组内残差有效维数 ≈4.3）。

**判决：FAIL。** 23 属组覆盖 179/334 种。观察 cos 0.539 [0.506,0.658] 但观察−置换 = −0.017 [−0.055,+0.015]，组级置换 p=0.52——表面可预测性被组内低秩几何完整解释，属内不含可转移的个体差模板。Sanity 过：属内 δ 余弦 0.878 > 跨属 0.658。

**正发现。** ① 跨前缀（花/叶）δ 复现 0.9986——个体差跨上下文极稳定，排除"语境漂移"替代解释；② 属内残差互余弦 −0.004（|cos| 均值 0.195）——嵌入层残差近正交（−0.051）的状态层复现；③ δ 含强全局"名称形式差"共享成分（跨属 0.658）。个体身份载体画像收敛：每物种一个跨上下文稳定、属内近正交、不可由邻居组合的方向。继 P4560 线性核判负后，"用同属邻居当老师"的 M 全路线封闭；M 唯一活路 = 名字自身的条件化递推（P4557 机器同物跨名版）。对 ROME/MEMIT 邻域外推式编辑给出原理性限制证据。

**产物与复核。** [summary.json](tests/glm5/result/p4567_mmap_v2/summary.json)、[pairs.csv](tests/glm5/result/p4567_mmap_v2/pairs.csv)、[运行日志](tests/glm5/result/p4567_mmap_v2/run.log)、[MEMO 正文](tests/glm5/result/p4567_mmap_v2/memo_body.md)。审慎边界：判决对象是 hs[20] 状态差 δ，非 B20–35 写入 U 本身（U 未落盘，直接判决需一次 GPU 重放）；k=2、50 次置换功效有限；已暴露材料非盲测；限 Qwen3-14B 花色 hs[20] 层。

**停做与下一步。** 停做：属内模板映射的更高维扫描（k>2）在功效不足前不做；不在未过门时把任何邻域外推当编辑候选。下一步：① 同物跨名版递推预测（名字自教师，复用 P4557 递推机器）；② 一次 GPU 重放 B20–35 名源写入 U 后对 U 直接重跑同置换检验；③ 群体图谱复用谱/路由树（P4565 数据，跨类组 CPU 聚合）。三门未过前纪律照旧：不调阈值、不写权重、不做持久编辑。

## 132. P4568 跨名证据纠偏与条件路由 [2026-12-21 07:46]

**[技术更正与研发方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L10473)。** 对读 AGENTS §0.15–18，长期规则不变。保留 §131 原始记录，暂停采用其中身份稳定、近正交、邻域方法全部排除和递推唯一的推断。仅同机核验旧结果及公开文献，未新增模型测试，未接触中心。运行 [p4568_readback.py](tests/gpt5/p4568_readback.py) local 和 verify 核对原始代码、计划和数据哈希、行序、0.9986 与图，[审计结果](tests/gpt5/result/p4568/audit.json) e35a9a3a916becc348fad901500711cae1f9fac57daf1ea14fbb27117092aafd。

**防止重复误读。** [P4560 行序](tests/gpt5/p4560_base.py#L118)为 4×物种序号+2×名称+焦点。pool20 的[六列](tests/gpt5/p4560_early.py#L32)是正常、切 B0–7 名内回看、两窗名内阻断、两窗前缀阻断。JAMU2 的 36→38 行换名，36→37 换焦点。P4567 对四行平均的 F−E 是名内回看效应，0.998575 是同一行两种前缀阻断各减 E 后的相似度。[投影](tests/glm5/p4567_mmap_v2.py#L138)输入真实目标，留一对仍可能共享端点，观察和置换的重建基底样本数也不统一。不能据此关闭跨名映射。

**[真实跨名结果](tests/gpt5/result/p4568/retrieval.png)。** P4560 strict/near/other 42 种按属等权，随机 17.1%，嵌入 12.9%，正常 hs[8/12/16/20] 为 49.0/45.0/39.1/35.6%，去除 B0–7 名内回看后 28.5/26.3/22.7/19.5%。外部检索和模型实际采用分开。hs[20] 超随机差区间含零，原连续门未过。P4534 的共同项与分差余弦不等于信息存活率。P4548 的 484 维只适用于受检的首块 V 路径。

**下一步。** 固定自然条件，分开做异名匹配、跨名位移预报和同物颜色分差救援。按科整体留出，目标不进预测，词形/长度/先验/活跃同幅对照随行。先复用 hs[8] 及中层数据，检验名内注意到后续提问处读出的增量预测，拆分 QK、V/O 和门控乘积。仅有几何结果不能升级为颜色身份调用。

## 133. P4569 B0–7 跨名检索、门控救援与逐层图谱 [2026-12-21 08:26]

**[记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L10508) · [报告与命令](tests/gpt5/result/p4569/README.md) · [本地清单](tests/gpt5/result/p4569/final.json)。** Qwen3-14B 离线串行，旧 334 种 1,336 题。clock1 显存保护退出，clock2 主机暂存后 24 条件跑完，rescue1 追加九条件，重复条件分数一致，111 项读回通过。未查中心、未归档、未改权重。长期规则不变。

**[整段形成](tests/gpt5/result/p4569/client/span.png)。** 42 种严格组同属同色、换名称和焦点、属等权，hs[0] 12.88%，hs[8] 末片 15.83%、去末片 38.85%、整段 48.97%，随机 17.08%。全切 B0–7 名内回看，两侧同切 28.46%，只切查询 24.26%，固定库救同题门控 49.74%。单块主导未证。B7 末片门控乘积同名重叠 95.48%，真异名 10.47%，错物异名 10.64%，不可据此判身份。

**[救援](tests/gpt5/result/p4569/client/rescue.png)。** 全体正常、全切、等数前缀对照、救门控、救 up 答对 1194、314、1190、1136、529。另 271 种配平组 G 按 11 色分数误差恢复计，同名换焦点比错物高 23.42 点，真异名减错物 −0.35 点 [−2.23,+2.04]。供体带入候选名后的 75.45% 检索不能当自主识别。源码入口「分析研究 → 模型分析 → 颜色知识图谱 → 跨名形成」，保留 p4569、p4566、p4563 目录。构建、字段和浏览器检查通过，未打包发布。

**下一步。** 复用保存场，先按词片数与位置分组，再在留出科上做门控 × up 来源交叉并配平 down 写入，追踪提问位 QK 和 V/O。区分外部匹配、无真名输入的预报、颜色分差的因果救援。只改善检索就停止该迁移解释，不能宣称已找出可编辑的跨名事实。

## 134. P4570 物名联合计算与中层分支交叉救援 [2026-12-21 09:35]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L10541) · [报告与操作](tests/gpt5/result/p4570/README.md) · [校验](tests/gpt5/result/p4570/final.json)。** Qwen3-14B 原 334 种 1,336 题。cross1 30 条件、query1 事后 15 条件离线串行，重复条件逐项一致，88 项回读通过。不接中心、不改权重，旧样本无独立确认。客户端「跨名形成 → 交叉救援与中层读取」联动七处查询、五种图和群体干预，保留 p4570、p4569、p4566、p4563。构建和浏览器通过，未发布。长期规则不变。

**[配平交叉](tests/gpt5/result/p4570/analysis/stats.csv)。** 271 种同属同色，按 down 写入差配平。门控与 up 真真、真错、错真、错错的 11 色分数恢复 G 为 26.50、19.85、21.15、26.15%。交互 +11.65 点，真真减错错 +0.35 点 [−1.55,2.58]，身份选择性未过。hs[8] 整段、去末片、只末片恢复 99.79、74.12、43.03%。学名偏此前，异名偏末片，长度混杂。按科五折预测未可靠胜过末片与嵌入。

**[中层调用](tests/gpt5/result/p4570/readout/query.csv)。** B8–19 只接物名 K、V、两者 G 为 2.63、16.79、20.36%。仅在 hs[20] 接回完整物名达 93.72%，不能相加。单给物名后换行 14.49%，给 color 1.58%。同名换焦点 Q 对另一焦点读取位移的误差改善 −5.45% [−12.37,0.89]，优于反向仍未通过。

**下一步。** 暂止等价的异名分支搬运。交叉改变分隔符、距离和后继传播机会，区分词片与位置。分别控制前缀 K/V、物名 K/V、Q 和后续 MLP。在新科和新句式先预报响应与颜色分差，再阻断救援。禁止从跨名检索或单位置恢复推断可编辑身份。

## 135. P4571 分隔符×距离正交操纵：问题侧身份读数与行为端点 [2026-12-21 23:16]

**[GLM5 记录](research/glm5/docs/AGI_GLM5_MEMO.md) · [PREREG](tests/glm5/result/p4571/plan/PREREG.md) · [统计](tests/glm5/result/p4571/analysis/stats.csv) · [摘要](tests/glm5/result/p4571/analysis/summary.json)。** 预报关第一步：2×2（A 原题/B 空格分隔/C 换行+中性填充/D 空格+填充）只动名字后 token，5,344 序列 73 分钟串行，峰值显存 3,985 MiB。smoke 修正两处工程（torch 注入、右对齐改左对齐恢复名字态逐位不变性）后 PREREG 修订在案（P2/P3 放宽，bf16 归约路径差异）。行为对比 reshape 轴序 bug 已修复重算。

**判决。** ①名字区不变性：name_hs8 四变体 strict hit 全部 0.4897 逐位同（操纵确实只动名字后计算）。②主结论：原始题问题侧状态几乎不带个体身份——qhead_hs8 A=0.1583 ≈ chance 0.171，qhead_hs20 A=0.104；hs[8] 身份信号住在名字区（0.49）不在问题区，P4570 q1 换行强读出不能解读为问题侧带身份。③分隔符不是身份载体：sep_state '\n'=0.2244 vs ' '=0.2170 差微小（均略高于 chance 上界 0.204），「换行存色」进一步削弱。④行为轻微损伤：B/C 各 −28 题（2.1%）、D −16，方向一致不显著。⑤探索性（弱证据）：推远问句使问题侧身份检索上升 dist C−A=+0.0391 [+0.0052,+0.0785]，hs20 C/D 0.238/0.225 vs A/B 0.104/0.125；第二估计 D−B 不显著，多重比较未校正，只登记待因果检验。

**下一步。** 预报关主体（新物种+新句式冻结、仅从当前名称预报、胜词形/属级/末片三基线，再阻断+同幅对照+救援）；距离效应位置级因果检验；sep_state 属内居中复核；客户端「跨名形成」加四臂图。禁止从检索阳性推断自主身份调用或可编辑性。

## 136. P4573 稳定功能和条件递推，兼核 GLM5 P4572 [2026-12-22 00:43]

**[GPT5 公式与判据](research/gpt5/docs/AGI_GPT5_MEMO.md#L10574) · [交互比较](tests/gpt5/result/p4573/flower-mechanisms.html)。** 理论审查，无新实验或中心动作。以归一化后 gate、up 两个投影解释单元多对一，再逐来源分解固定前向下的乘积。来源分解、跨层低秩假说、训练中递归泛化、实际干预效应四者分别记账。长期规则和阶段边界不变。

**[GLM5 P4572](research/glm5/docs/AGI_GLM5_MEMO.md#L44172) · [最终表](tests/glm5/result/p4572/analysis/stats.csv) · [实现](tests/glm5/p4572_forecast.py#L449)。** 142 个新增物种、旧属新句式。名称嵌入和预测中层代理的 MSE 10.438 优于属均值 19.687，最终分数 1.352 劣于属均值 1.026。代理用输入嵌入行，模型输出头未绑定；31% 属均值预测器命中率不能当模型命中率。复核 smoke 广播、固定字符散列、分基线置换。未见属、真实身份调用、个体编辑均无结论。

**下一步。** 复用已存材料校准 Y1 与 Y2、分离残差直通和新增写入。按新实体与新模板提前预测同一组单元的有符号响应、来源交互及颜色分差受损，胜词形、属级、末片和同预算线性基线后做原模型阻断、等幅对照与救援。P4572 已开封，不再作调参后确认。若只读出代理或只见共同色偏，停止升级为个体机制。

## 136. P4572 预报关主体：新物种新句式下仅从名称预报 [2026-12-22 00:26]

**[GLM5 记录](research/glm5/docs/AGI_GLM5_MEMO.md) · [PREREG](tests/glm5/result/p4572/plan/PREREG.md) · [统计](tests/glm5/result/p4572/analysis/stats.csv) · [摘要](tests/glm5/result/p4572/analysis/summary.json)。** 142 个新物种（P4534 评估池∖bank 359，属覆盖 22 属，元数据 only，种子 4572）+ 新句式，284 序列 GPU 509 s（峰值 3,788 MiB）。训练 = bank 334 物种冻结读数（P4571 field.npz，零 GPU）。预报器 A=名称嵌入行求和岭回归；B1 词形 trigram/B2 属级均值/B3 末片；属聚簇自助 4000 + 属内轮换置换 1000。gate 实现两处方向 bug 已修正重跑；置换穷举改随机 1000 次（PREREG 偏差登记）。

**判决 SPLIT_FORECAST。** ①行为端点：G1 判负（A=1.352 vs B2 属级=1.026，Δ=−0.327 [−0.499,−0.174]），G2a/G2b 区间跨零——属级统计统治行为预报；top1 B2 0.771>A 0.754。②中层响应（name_hs8 logit-lens）：**G3 过**（A=10.44 ≪ B2=19.69，Δ=+9.249 [+3.632,+15.992] p=0）——仅从名称嵌入行可预报新物种新句式的 hs[8] 颜色读出，显著超越属级与词形。③置换双面结构：Y1 obs −0.330 > null q97.5 −0.423（A 含真实个体信号但净贡献为负，校准失败）；Y2 obs +9.504 ≫ null +2.792（强个体信号净胜）。④Y2 top1 上 A 0.465 < B2 0.577——MSE 口径可预报、判别口径未过。⑤新句式模型行为退化（top1==gold 0.31 vs 旧 0.88），预报目标仍有效。

**结论。** M 路线在中层复活（身份=名称的可计算函数，在 hs[8] 读出层面公式化可行），在行为端点死亡（属级先验覆盖）。与 P4571「身份住名字区不流问题区」互证。

**下一步。** ①中层公式化：岭回归→闭式/递推公式（L·R·n(e) 结构检验）+误差界；②阻断/救援定位行为读取处属级先验压制个体信号的层；③中层公式化通过后按 PREREG 做预测位置阻断+同幅对照+救援。两大验收目标未闭合。

## 137. P4574 名称新增写入、稳定单元和 Gate × Up 来源 [2026-12-22 01:21]

**[GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L10620) · [复算与判据](tests/gpt5/result/p4574/README.md) · [清单](tests/gpt5/result/p4574/final.json) · [功能图](tests/gpt5/result/p4574/client/functional.png)。** 离线，无中心动作。P4572、P4573 分别在前两个同号 136 节，按 Phase 区分。P4572 模型 11 色命中 66/284，两名均中 22/142，31% 是属均值预测器。原代理用输入嵌入，校准表见 forecast/report.json。D=Σ名称(hs[8]−E) 的嵌入和预测 MSE 4.669，拼写 5.269，按词片平均后学名优势区间跨零。最终中心化颜色仍输属均值 1.095 对 .781。同一 P4569 轨迹固定键 4.357，自由递推 5.284，属内也输。勿再用同面板自回灌求和状态作新确认。

**原生和精度复核分开。** Qwen3-14B 物名后首个换行，neuron1 有 B0–19 全部原生 z 和每层 16+16 候选与对照的来源。unit1 单独阻断。176 种、20 科评估，151 种有错物配对。B12 原生 BF16 无单元双名称过门。precision1 显存保护停止，precision2 后段 FP32 复核首选与原生一致 700/704，14495 对 390 是整体和属内均有跨焦点效应的候选，换名个体特异性未过。不要将精度敏感的 3 个属内候选或同物异名合并优势当作原生机制。原生与后段 FP32 用真实乘积乘固定作用向量相对零预报减误差 −0.32% / 8.52%。无人为参数写入。

**恢复。** 客户端「分析研究 → 模型分析 → 颜色知识图谱 → 跨名形成 → 稳定单元与来源」。source.v1 只读 atlas/board.json、tiles.bin。运行 tests/gpt5/p4574_audit.py 核对 116 文件，前端旧依赖见 prior。下一步按位置预测名称早段的来源和后段上下文条件化的作用方向，B1 对照 B12，先定新属新模板、同剂量与精度基线，再双向盲验。继续限于隐式花色和单条精确修改。

## 138. P4575 完整物名逐片递推与 B12 双单元 [2026-12-22 01:49]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L10714) · [报告、公式与实图](tests/gpt5/result/p4575/README.md) · [本机清单](tests/gpt5/result/p4575/final.json) SHA256 `9a33ea9c6399f622a222c0d0c3b0ad642cfa19550648e3e006a34a8d4542881e`。按用户指令完全离线，Qwen3-14B 单卡串行，原生 native1 与 B12 起后段 FP32 float1 都已完成。复用 1620 题、9535 个物名词片及 15 路干预，勿重采。已开封材料，无新盲测。复核入口 tests/gpt5/p4575_audit.py。
- B0–7 只切名内前一片对 hs[8] 造成的均方变化为等边数切首片的 3.19 / 3.26 倍，未匹配距离和原注意力质量。茉莉 JAMU2 到 B12/14495 是局部反例。预测 h⁸−E 的 384 坐标自由递推判负。探索性全维近片加权历史（0.65）与当前片交互，整名 MSE 从只看当前片 4.3115 降到 3.5595。16 次写入求和等于端点预报是代数恒等式。对三类切断效应只降低 17–28% 误差。
- B12 首个名后换行，14495 和 390 在不同上下文的下游响应不同。用本题正负脉冲估计联合消融分差，后段 FP32 比零预测减误差 99.73% / 99.97%，原生 BF16 增误差 82.79% / 153.21%。FP32 消融未改 11 色首选。学名和异名间未见双向优于错物和不救的选择性救援。不要把本题探测、同名救援或 390 当作提前预测、身份找回或沉默对照。
- 客户端「分析研究 → 模型分析 → 颜色知识图谱 → 跨名形成 → 逐片递推与双单元」只读 joint.v1。逐行及浏览器核验通过，前端 63 项通过，构建有体积提示，未打包发布。第 17、18 条无变化。
- 下一步分开验证输入与下游。冻结现核，在新属、新模板比较同预算调权加法与交互并配同距离内容对照。沿换行到最终提问拆 QK 与 V/O，在不探测本题时预测作用方向，再钳制两单元量化浅层影响经过它们的份额。若跨名或原生精度不稳，保留局部结论，不能升级为精确编辑。

## 139. P4576 新属递推、距离与内容及 B12 双向钳制 [2026-12-22 02:30]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10802) · [报告与截图](tests/gpt5/result/p4576/README.md) · [本地清单](tests/gpt5/result/p4576/final.json) SHA256 `54f70b29500d5eebaa7b006b2de727d953094cab6304f33f7f70f6193bdffea8`。按本轮指示离线，无中心操作。Qwen3-14B 单卡 causal1 已完成。复用原生分支、两精度 15 路干预和预测，勿重跑。P4534 旧池内 438 种、88 个相对 P4575 新属、两个新焦点模板、1752 题，不是全项目盲测。正常原生花色命中 708/1752，多数色 524。
- 冻结 0.65 历史和乘积核整名 h⁸−E 均方误差 5.8448，当前片 6.1459、近片加法 6.1650、调权加法 5.9931。四格及属内均优于后两者。ARPA11 学名是反例。B0–7 仅末片到前一片的 K 相对距离 1→4 与同物异名/错物异名 V 交叉。同属同色 304 种四格均未分开真伪。86 种严格组仅学名原距离有弱优势，未确认纯语义。
- 切名内相邻边改变 969/1752 原生首选。换行处 14495+390 联合恢复 G 为 −0.0306%，反向移入 +0.0132%，后段 FP32 为 −0.0108%、+0.0190%，均跨零。停止将两单元当主中介。跨模板 hs[12] 提前预测判负。探索性同模板按科留出，两位置交互在后段 FP32 降误差 48.32% / 51.09%，原生仍负，不代替跨模板结论。
- 客户端「模型分析 → 颜色知识图谱 → 跨名形成 → 新属与跨层钳制」只读 clamp.v1。1752 行、浏览器、63 项测试和构建通过，未打包发布。复算用 tests/gpt5/p4576_audit.py finish。第 17、18 条无变化。
- 下一步在旧属/新属 × 旧问法/新问法上分离迁移损失。沿名内切断后仍未恢复的颜色分差，先测 B8–19 整段名称到七个提问位置的 QK 和 V/O 群体救援上限，复用 P4570 对照，再缩小到有效单元。校准原生脉冲分辨率，留整模板预测两位置响应。若未过双向保护与跨名验证，不升级到单条持久编辑。

## 140. P4577 属与模板交叉、七处提问选择与写入 [2026-12-22 03:38]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L10890) · [报告](tests/gpt5/result/p4577/README.md) · [逐层读数](tests/gpt5/result/p4577/layers.md) · [本机清单](tests/gpt5/result/p4577/final.json) SHA256 `785cdbea9664eed7910bf4b90bd48d4899905835f076fcaab02a4a1259e90bfa`。按用户要求离线，未更新客户端。cross1 首跑 B8 中止，cross2 完成。复用 580 种、4640 题、每题 18 臂双向，勿重采。复核用 tests/gpt5/p4577_audit.py finish。AGENTS 第 17、18 条未改。
- 旧属 142 种和新属 438 种同名配对长短模板。输入交互核 h⁸−E 的整名误差依次 3.092/3.593、5.539/5.845。新属劣势集中在属均值误差。旧属长短模板仅答对 133/568、148/568，均未超过多数色。不能从真实作答路径推出可靠花色记忆。
- 只切 B0–7 名内相邻边。B8–19 接回名段 K/V 在 hs[20] 七处状态恢复 90.89%/86.67%，最终分数仅 17.11%/21.48%。只在 B20 起接回为 91.40%/89.90%，从 B8 一直接回为 99.67%/99.44%。V 胜 K 和旋转，完整注意力选择与名段值分开记账。长模板换行较强，短模板旧属反向其余六处胜，换行通用主导判负。
- 实测换行与其余六处分差近似相加。同模板从正常 hs[8] 预测 KV 干预分差，三位置交互核降误差 68.0%/49.8%，扣除属内共同趋势后仅 7.94%/9.30%。跨模板预测焦点差仍弱。下一阶段固定 hs[20]，分开 B20–25、26–31、32–39 重新读取与状态继承，再检验 B13 换行、flower 和其余五处的组合。先验证同属同色错物保护与跨名选择性，不把同题救援当作事实修改。

## 141. P4578 固定 hs[20] 的三段重读与 B13 联合干预 [2026-12-22 04:37]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11033) · [报告](tests/gpt5/result/p4578/README.md) · [分段与位置](tests/gpt5/result/p4578/effects.md) · [逐组判据](tests/gpt5/result/p4578/checks.md) · [提前预测](tests/gpt5/result/p4578/forecast.md) · [本机清单](tests/gpt5/result/p4578/final.json) SHA256 `b90e3264608e13610daf044b774dd2bbd5de0d5554fe8d388cb89b087c6b6262`。Qwen3-14B fixed1 已完成，复用 580 种 4640 题，含两条 hs[20] 七位置原场，勿重复。运行 tests/gpt5/p4578_audit.py finish 核验。按用户要求离线，不更新客户端，AGENTS 第 17、18 条未改。
- A=B20–25，B=B26–31，C=B32–39。固定受损提问状态，ABC 正向重读 G 长短 91.40%/89.90%，AB 91.11%/89.45%，只换成正常提问状态而保留受损物名 18.55%/23.08%。旧新属两模板双向均支持重读胜继承和 A、B 各有增量。C 在旧属正向未过门。正常状态硬遮全部再只开放 B 恢复 94.93%/94.15%，分母另计。ARPA11 全段救援仍红，正常绿。
- B13 换行、flower、其余五处联合正向当层状态恢复 16.87%/17.06%，最终分差 0.82%/1.26%。换行普遍主导和 B13 稳胜邻层未过门。实测单段二阶组合需六项，预测 ABC 为 99.67%/99.68%，直接沿用 AB 已 99.05%/99.09%。单凭正常 hs[8] 预测 ABC 仅 2.51%/0.95%，不能把组合复算当提前预测。
- 旧属训练新属测试，物名和、换行、末位联合核预测 hs[20] 正常减受损变化，同模板 51.19%/50.26%，属内 9.64%/11.80%，长转短 15.88%，短转长 3.32%。单独预测 A 分差 70.82%/51.45%，B 则 −15.23%/−2.82%。下一步固定 hs[26]，交叉 A 历史、B26–31 物名 K/V 与提问 Q，比较即时 O 写入和最终分差。新前缀正交控制间距与措辞。未过属内预测、跨名和同属同色错物保护前不升级到单事实编辑。

## 142. P4579 固定 hs[26] 的 QKV 交换和前段历史钳制 [2026-12-22 05:58]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11123) · [报告](tests/gpt5/result/p4579/README.md) · [逐组](tests/gpt5/result/p4579/criteria.md) · [提前预测](tests/gpt5/result/p4579/forecast.md) · [本机清单](tests/gpt5/result/p4579/final.json) SHA256 `9fa5fc192c7f1ad4a11b5e26c36e42c4247002ed7537d21858689168b7eb0312`。离线，不改客户端。Qwen3-14B split1 显存保护停，split2 完成。复用 580 种、4640 题、每题 54 槽、hs[26] 四组七位置和六层动态。首轮七数组与成功轮同哈希，保留成功轮。核验 tests/gpt5/p4579_audit.py finish。第 17、18 条未改。
- A=B20–25，B=B26–31。E 受损起点固定 hs[26]，B 正向救援长短模板 Q −2.93%/−4.24%，K 2.92%/5.75%，V 28.65%/30.22%，KV 52.25%/65.73%，QKV 71.49%/75.04%。V 胜 Q、K、旋转 V 且 QKV 胜 KV 均 16/16。A 先救援再换 B 的 QKV 达 94.89%/92.58%，ARPA11 长模板仍红。QKV 二阶组合只在 2/16 格稳胜双项。
- B 的物名 K/V 保持受损，逐层换入 A 已恢复时的历史 Q 可复现 A 分差 26.48%/7.78%，Gate 与 Up 同换 88.88%/83.17%。六层全部七位置大范围充分性，未证少数单元必要。前段接回时物名注意力总量下降。hs[20]→hs[26] 扣直通后，带均值的七位置式只胜同位置 0.20/0.29 点。
- 正常 hs[26] 三处查询预测 V 干预分差 −0.75%/4.18%，KV 为 10.61%/26.98%，属内 KV 区间跨零。下一步采 B26 入口逐片物名与分头 K/V、提问 Q、O 写入，检验选择、值与读出匹配。等长换措辞、同措辞换间距，预报未见属的有符号增量，并用同属同色错物和无共享词片真异名验证，暂不做持久编辑。

## 143. P4580 从 B26 追整名 V 与单头匹配 [2026-12-22 06:19]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11274) · [报告](tests/gpt5/result/p4580/README.md) · [逐片与预测](tests/gpt5/result/p4580/formation.md) · [配对区间](tests/gpt5/result/p4580/conditions.md) · [本机清单](tests/gpt5/result/p4580/final.json) SHA256 `0f395ad6340924017247b6b99d42414cd6a880b6ba42625398d85d423e0cba1f`。离线 trace1 完成，未改客户端、权重及长期规则。复算 tests/gpt5/p4580_audit.py finish。复用 580 种、4,640 题，53 个时点逐片 V 投影、原生 Q/K/V、7 处物名权重与 40 头局部写入变化，每题 72 槽。F 正常，E 仅禁 B0–7 物名内回看紧前片。
- 旧属训到新属，当前嵌入、联合历史、完整 hs[8] 对正常 V 相对位置均值降误差 8.23/6.84、18.09/16.73、43.08/40.07%。hs[8] 扣直通几乎不变。预测 F−E 只余 11.32/10.71%。限定在终点 V 坐标的条件标量递推从零滚动无增益。B8–19 MLP 同向投影约 54%，固定终点归一化约 43–45%，属代数分解。
- 同属同色错物与无共享词片真异名跨模板二选一，307 种 614 次，整名平均 V 为 73.29/74.59%，末片约 58/57%，整名 hs[8] 71.82%，外部读出。单 B26 全头 QKV 救援 6.08/6.22%，远低于六层。加 K 在救援、逆向作用相反。旧属长选 H33，新属短同题对照优势 −0.28/+0.61 点，双向未过。ARPA11 接回全层头仍答白。不要据此定位编辑地址。
- 下一轮用 hs[8] 全坐标预测 B8–19 注意力和 Gate × Up 的逐片新增量，比较跨方向低秩与标量缩放。新材料等长控制，真别名和同属同色错物配对，锁定 QK 后分片换 V，检验 B27–31 多次读入。若仍只恢复共同倾向，停止个体绑定解释。

## 144. P4581 整名递推和身份调用的联合盲验方案 [2026-12-22 06:26]

- [GPT5 路线复核与详细方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L11386)。本轮只复核文档、代码和结果口径。未开新测试，未冻结新材料。第 17、18 条不变。P4576 的 304 种是早层单边更换，P4580 的 307 种是完整物名外部匹配。P4578 的 99.67% 使用实测干预量。三项都不能证明模型会按身份查取个体花色。
- 先做全历史排重、行为鉴别力与按科聚类的功效估计。580 种只作开发。比较 B8–19 跨方向低秩递推与词形、属级、末片、整名、仅查询基线，按输入边界和自由滚动分账。在新种、新属与新模板上先保存预测，再用同属异色分差和同色保护双向检验真别名调用。保留小规模可逆干预用于区分替代解释。失败只淘汰受检方法，不能推出个体 V 不可预报。仍只做颜色，未改客户端。

## 145. P4582 新物种和模板，B8–19 低秩滚动与整名异名救援 [2026-12-22 06:52]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11422) · [报告](tests/gpt5/result/p4582/README.md) · [逐组](tests/gpt5/result/p4582/intervals.md) · [预测承诺](tests/gpt5/result/p4582/predict/commit.json) · [本机清单](tests/gpt5/result/p4582/final.json) SHA256 `169f609996c7226cdb05a9adb1a6ad13dcc646d85622af893736166533bbfa8e`。离线完成，未改客户端与长期规则。复核 tests/gpt5/p4582_audit.py finish。开发和测试各留 B8–19 24 个原生状态，勿重采。input1/2 资源门停，input3、test1 完成。P4582 面板已开，预留 41 种不算已验证。
- 172 种前向，花色主分析 158 种、46 科、632 题、3558 词片位置。两条俗名源编码异常，去除后方向不变。正常 V 与断边差 D 相对位置基线降误差，24 步条件式 34.95% / 10.34%，同预算加法 34.78% / 9.79%，直接 hs[8] 联合 37.88% / 11.05%。D 乘积相对加法有小收益但未达 1 点，也未胜自乘。新属 D 仅 7.15%。停止扩大固定乘积式。
- B26–31 固定受损 QK 和物名外 V。严格同色等长 30 种 9 科 80 题，接回原名、真别名、错物的 G 为 40.38%、11.41%、8.55%，真减错 +2.87 [−0.11,6.21] 点。首选对 22/4/8，F 42，E 6。各格仅 7 科，不能确认跨名身份调用。Eriogonum chrysops 原黄，断边蓝，三种均白。
- 优先用已开数据验证 B8–13 可学习的历史选择和跨步损失，重点预报断边差与最终分数增量。补齐严格对照科数与编码审核后再开新锁箱。对照须包含同宽线性、加法、自乘和直接 hs[8]。不将分段重新起算当作因果归属。

## 146. P4583　B8–13 联合递推、写入基底和扩展同色异名 [2026-12-22 07:45]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L11515) · [报告](tests/gpt5/result/p4583/README.md) · [逐步与分组](tests/gpt5/result/p4583/tables.md) · [逐题](tests/gpt5/result/p4583/pairs.csv) · [本机清单](tests/gpt5/result/p4583/final.json) SHA256 `8717b218b008e1863df2cbf386d7fa1f49dd4a840e1cef0e1c839d106d3a16b6`。本轮离线，未动客户端、原模型和长期规则。入口 tests/gpt5/p4583_validate.py finish。复用 cause1、learn2、eval2、check1、axis1/2、sign1。learn1 正交检查、eval1 形参失败已恢复。580 种训练，158 种已开评估，扩展中 676 种训练外，未开原预留 41 种。
- 原基底可学习历史跨片乘门联合 H/V/D 35.81/36.95/12.16%，D 胜固定历史 0.155 点、胜单步 0.279 点、负本片门 0.349 点，主判未过。终点误差 64.19 点中 54.95 点在共享基底外。探索改用训练集 hs14−hs8 协方差同宽 256 维，保留学习历史加法和本片双投影乘门，实际 H/V/D 42.93/39.82/13.31%，训练外扩展 44.38/42.52/13.76%。尚未独立确认。
- 同属同色 513 对，严格 3020 题 60 科。B26–31 固定受损 QK 和名外 V，接原/真/错 G 为 42.49/16.05/15.44%，真减错 +0.61 [−0.03,1.45] 点，首选对 1008/1016。双向共同集学名与俗名受体的真名救援差 32.51 点，错物差 32.72 点，勿把名称方向差记作身份。ERBR8 真俗名仍紫、错物回白。1884 题训练外双侧子集，用最佳探索 V 距离预报谁能恢复仅 45.33%，真实 B26 V 距离 49.26%。
- 下一步先用旧状态交叉输入与输出基底、同秩旋转和多种子，确认改进来源。用受体 QK、分头 O 写入、下游色差敏感度预报有符号干预分差，分清真实 QK 条件预报和仅 hs8 预报。先封存预测再开新种，双向保护。停止用裸 V 距离认定身份，勿只加秩或重复扩同类换名测试。

## 147. P4584 可塑性与花色调用的联合研究方案 [2026-12-22 11:18]

- [GPT5 方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L11586)。仅判读，最近真实运行仍为 [P4583](#L1764)。未开预留 41 种、未训练、未动中心或客户端。长期范围仍为颜色。
- 继续基底交叉与受体 QK、O 写入的有符号预测。同时对同一批花色问题预报一次受限更新会怎样改变本名、未教别名和同色近邻，先用小步有限差分验证。分清用真实梯度的局部诊断与仅凭上游状态的外推。随后在同一基线的独立副本验证双向改色、重载、跨名和最坏误伤。未冻结为正式实验。
- 不把 32.51 点解释为身份作用，错物也差 32.72 点。未过门不等于效应为零。词频与方向范数仅作描述，研究形成规律优先操纵暴露次数、上下文和后续干扰。旧方向对齐和适配器成功均不能单独还原原训练史。

## 148. P4585　状态写入复核与跨名改色干扰 [2026-12-22 12:07]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L11613) · [报告与入口](tests/gpt5/result/p4585/README.md) · [干扰矩阵](tests/gpt5/result/p4585/kernel.csv) · [单步明细](tests/gpt5/result/p4585/interference.csv) · [重载](tests/gpt5/result/p4585/edits.csv) · [清单](tests/gpt5/result/p4585/final.json) SHA256 15eb8bc7ca8657f66b1dd063b1e57540f443615d77aa0addede69c7b4861d94a。本机离线核验 p4585_check.py finish，未改基础文件、客户端、长期规则。复用 cross1、grad2、combined、step3、train1、reload1。grad1 反向缓存共用导致五处 down 失真，已全量重算。step2 非连续张量失败，step3 核对封存预测不变后重跑。旧分析见 superseded。
- 三种子复核 P4583，混合基底读、整段写入基底写的 S→E 在 158/676 种上 H/V/D 平均为 43.43/40.78/13.80% 和 44.72/42.99/13.86%。旧样本。96 对同属白花 1152 题，26 科各一对实测双向。完整导数单步正向对零降误差 ≥99.16%。18 对递推训练外仅词形、hs8 与 S→E 滚动估计 B13 真减错俗名符号 47.22%，降误差 −15.31%。两项任务不同。
- B19 正交扣除近邻学名原问后，绝对影响 0.4486→0.0168，改问仍 0.0774，近邻俗名 0.1592。真减错俗名优势增 0.03152 [0.00961,0.05423]，训练外 18 对区间跨零。B13 四臂 208 个适配器重载，各臂双向保护 0/26。Justicia longii 与 J. americana 只教一方学名后两学名都转蓝，俗名仍白。
- 冻结 S→E 作基线，分别预报输入和下游敏感度，比较受体 QK、O 与仅 hs8。用多个方向限误伤，保护拟合题和验收题隔离。先等目标增量与参数预算验证别名优势及最坏损伤。勿用状态重建替代身份、单题投影保护替代编辑或适配器反推原训练史。未开 41 种。

## 149. P4586　词嵌入交互与语义场竞争的验证方案 [2026-12-22 22:09]

- [GPT5 复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L11642) · [ARPA11 原表](tests/gpt5/result/p4577/analysis/by_item.csv) · [示例](tests/gpt5/result/p4586/flower-context.html)。本轮只核对原记录与设计。无新实验、无中心或客户端操作。最近实测仍为 P4585。
- 先用 P4577 的 580 种、两名称、两前文焦点、长短模板，在固定模板下预测物名×焦点双差及颜色分差。ARPA11 长模板仅学名随焦点改变首选，短模板四格均绿。P4575 名内核不随外部语境改变，P4577 已做模板共同偏移与按序号校正。334 种单物名相似性无法代替双物共现干预。
- 先判真实变化及跨名可重复性，再测定向选择和有符号写入，分开参数学习干扰。若仅重建状态，停止据此认定身份或竞争。下一轮冻结对照和留出条件，41 种未开。长期规则不变。

## 150. P4587　语义场五项假说审查与检验次序 [2026-12-22 23:03]

- [GPT5 复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L11669) · [二维说明](tests/gpt5/result/p4587/shared-directions.html)。理论审查，无新模型或样本分析，最近实测 P4585，前轮设计 P4586。未动客户端、中心或原模型，长期规则未变。
- P4543 的 c 是开发平均的非自身位置贡献经 O 投影，非属级项。P4570 换行 14.49% 是 B8–19 单位置接回名段 K/V 后分数误差恢复，P4578 不支持换行普遍主导。方向占用不能推出带符号学习干扰或容量。
- 优先用 P4577 旧数据检查同属异色例外与同属同色保护的覆盖和可辨度。预测固定色对分差与名称×焦点双差，拆开位置、选择、写入及下游敏感度。按真实梯度和仅上游预报分账，检验竞争、协作与无交互。P4585 的逐位置因子范围小于 Gram 覆盖，先核对再补测。41 种尚未开，不扩展到其他语言能力。

## 151. P4588　同属多数色与例外、跨名复用和干扰 [2026-12-22 23:40]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L11695) · [方法和结果](tests/gpt5/result/p4588/README.md) · [逐题](tests/gpt5/result/p4588/pairs.csv) · [本地校验](tests/gpt5/result/p4588/final.json)。Qwen3-14B，复用 P4577 与 P4585 已开材料，edge1 新做 416 输入 × 11 条件，完整接回差 0，精度切换首选 410/416。用户要求离线跳过中心，不改客户端。尚无独立确认。
- 1931 中排除全部 580 测试物种后定面板多数。96 例外两名两模板全答对 0。75 对只有 29 同伴、9 科。B8–19 提问处衰减两段 V，学名例外分差的属名效应 −0.208，后段 −0.008，联合交互 +0.070，预设竞争未过。后段配对效应 +0.252 按同伴等权降至 −0.013。B0–7 切前段到后段后，hs8 后段救援对问题救援无稳定优势。
- P4577 留科换模板，整名实测 hs8 预报 KV 救援配对差较零降错 11.47%，预报自然配对差反增错 30.62%。名内核预测 V 救援比零好，未稳定超过嵌入和。P4585 grad2 的 68 组一阶筛选，B34 O 两项约束后初过 3/96，扩大保护后归零。实际旧单步五法初过均 0/26。
- 停止用这批答错的例外切头定位事实。先只查预留 41 种的元数据与功效，补足跨名称可辨、同伴平衡的新属例外与同色保护，分开预测受体 QK、逐片 V 与下游有符号效应。先封存，再做等幅错物和异名救援。跨名自然差与保护条件须独立通过。

## 152. P4589　花色例外筛选、逐片读取与跨名联合救援 [2026-12-23 01:03]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11759) · [报告](tests/gpt5/result/p4589/README.md) · [预测封存](tests/gpt5/result/p4589/seal.json) · [本机核验](tests/gpt5/result/p4589/final.json) SHA256 d7ac76eb083a92bd5b1af12462516d411e1131f3b13592ed671b2022b6e2cb2f。Qwen3-14B，train1/test1/follow1 已完成，复核 tests/gpt5/p4589_audit.py。离线跳过中心，未改客户端、模型或长期规则。41 种只核元数据，4 个候选例外，未读行为。
- P4534 旧 1931 种逐种排除自身定面板多数。26 个清洁候选中 19 个双名新旧八问全对，但没有同属异色多数同伴也八问全对。9 个稳定的属与色对中 8 组同伴也更常答例外色。优先复核 SAEL6，EUGO 作反例。[同色保护](tests/gpt5/result/p4589/protection.csv) 23 对，disjoint=1 有 7 对，不重复、4 属，无双强标签。[材料](tests/gpt5/result/p4589/materials.json) 仅作行为筛选。
- 开发160种与测试118种按科隔离。换模板的封存交互核相对最强简单对照降错 V 1.59%、注意力份额 1.48%、ΣAV 0.99%，下游敏感度反增错 4.69%。原位置核含全长，严格前缀复算 V 1.50%、份额 0.72%，开发未见词片 V 增益接近零。下批须先封存严格前缀与去乘积基线。
- 学名两段写入交互 −0.136，异名 +0.006，主项方向不支持属压制例外。B8–19 单阻断只失去 2 个正确回答，B20–39 或联合失去 36 个，双段接回真异名救 9 个、同色错物异名救 8 个，同色错物同形式救 20 个。勿认定身份专属。先独立估计模型属偏好并校核标签，补真可辨三元组。等实际 O 写入强度后比较受体 K 与供体 V 匹配及下游敏感度，不再用同批答对数推断存储或容量。

## 153. P4590　模型属偏好、凤梨鼠尾草键值交叉与敏感度 [2026-12-23 01:28]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11811) · [报告](tests/gpt5/result/p4590/README.md) · [本机复核](tests/gpt5/result/p4590/final.json) SHA256 4bc03954bce6d0032b7056f6890fd7b349835c3a7f02e5a4f46899e5effa5fdc。Qwen3-14B，本地 path1、kv1、clamp1、order1、dose1 串行完成。tests/gpt5/p4590_audit.py 可只读复核。未接中心、未动 41 种保留行为、权重、3D 客户端或长期规则。
- [属级偏好](tests/gpt5/result/p4590/atlas.csv) 覆盖 304 属，166 属至少三种且首选唯一。[逐种剔除](tests/gpt5/result/p4590/leave.csv) 后旧 26 例仅 SAEL6 和 TRVE 偏离模型首选，后者仅半数。[全库筛选](tests/gpt5/result/p4590/exceptions.csv) 有 7 个清洁例外旧四问均对，无同属同色四问均对的错物。SAEL6 参考 18 种 72 票为紫37蓝26白7粉2，学名蓝、俗名紫，排除全部三元组后紫仅31/64。勿用目录多数冒充模型偏好。
- [K/V 交叉](tests/gpt5/result/p4590/exchange.csv) 104 问中联合阻断丢 43，等幅只接回 B8–19 救 2、只接回 B20–39 救 42。SAEL6 原红、阻断白，真异名和跨属同色错物配套 K/V 均四红。受体 K 下真 V 优势 −0.082 跨零。交互 +0.777，Holm p=.0078。固定本名仅倒 K、仅倒 V、一起倒分别救 12、11、42。配对重要，不能据此宣称身份调用。
- [提前预测](tests/gpt5/result/p4590/predict.json) 嵌入严格前缀 V / A 降错 2.68% / 0.99%，敏感度增错 2.51%。末问位 B32–39 固定 Up、门、两者，方向损失 53.3%、22.6%、64.9%。测得 ±5% 扰动的 hs26 原向量按科外推，敏感度较词形降错 13.46%，不属纯嵌入预测。[封存新剂量](tests/gpt5/result/p4590/dose.json) 完全切断 B8–19 主项降错 4.28% 区间跨零，首选改变 6/236，命中 3 误报 3。勿以 hs32 副项补过门。下一步整组留出重估属偏好，先找行为等强三元组。以自然状态预报 hs26 的扰动向量，分解 B20–31 的 QK、V 与门×Up，在新科新模板验证非线性剂量及首选改变。

## 154. P4591　语义场统一假说的检验方案 [2026-12-23 01:44]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11878) · [方案](tests/gpt5/result/p4591/README.md)。理论复核，无新实验，最新实测仍为 §153。共享轴与 softmax 不自动推出层级、关系迁移、逻辑优先级、独立性或高效容量。P4578 的 99.67% 是实测单段和双段合成。P4567 的组内低维未过配对置换。P4585 有真实受体梯度的干扰预报与自然前向预报分开。
- 先复用 P4590 的 R/T/W 九格探索双中心化交互秩。固定受体和读出，比较加法、低秩 K/V 配对与条件化递推。分开原始写入、耦合缩放、末端分差，按可用信息区分嵌入、自然状态和真实扰动。新科、新问法留出整行整列，封存后测。材料仍不足时只判配对，不推个体寻址。其余阶段边界及停做条件不变。

## 155. P4592　六源 K/V 交互与递推候选竞争 [2026-12-23 02:10]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L11918) · [报告](tests/gpt5/result/p4592/README.md) · [清单](tests/gpt5/result/p4592/final.json) SHA256 96547147dbb2de81ec32b41406940039ee792b3b72ad2a880efd7d76d9935909。离线跳过中心，客户端未改，Qwen3-14B 六轮 CUDA 串行 13,796 次含回放。复算用 tests/gpt5/p4592_verify.py final。P4590 九格未重采全表。现有 388 张六源表含释放对照。新 48 科三物双名均已开封，不再作新盲测，未调用 41 种保留行为。
- [留出表](tests/gpt5/result/p4592/testGrid.csv) 24 科，K/V 双中心交互占 29.95%，逐色秩二剩 0.90%，同题跨色共用左右方向最多解释 87.92%。名型投影占 52.81%，跨名型配套优势 +0.005 跨零。整科及问法联合留出，[提前预测](tests/gpt5/result/p4592/equalScore.json) 8 项均未过，禁止用看过部分干预的补全顶替。
- [第三受体](tests/gpt5/result/p4592/thirdResults.json) 27 格推 9 格总分较名型降错 41.48%，交互 42.24% 校正 p=.0804。同预算秩二较秩一总分降错 4.22%，两者首选同为 390/432。[开封后对照](tests/gpt5/result/p4592/robust.json) 共享线性总分点值更好，区间跨零。下一步在新科轮换受体、名型和行列，冻结共享线性对逐题秩二，逐步撤去已知干预。B8 固定 Q 下先按头与词片重建选择差×内容差，再预报后层缩放和门控。优先行为等强同色错物与属内例外。若换序失效，停止解释为共享语义。其余阶段边界不变。

## 156. P4593　共享公式换序反例、B8 与 B34 [2026-12-23 02:45]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L12012) · [报告](tests/gpt5/result/p4593/README.md) · [本地清单](tests/gpt5/result/p4593/final.json) SHA256 e279e8636f0eed06f1ed6b98709f5664df6ca240a514294dd47583cb136611c9。离线，客户端未改。cal1 内存门中止，两个重复数据文件可从 cal2 找回。cal2、test1、follow1 已核验，复算 tests/gpt5/p4593_verify.py follow1 final。相对拟合 24 科留出 30 科 90 种，旧行为已见，只有 5 科连 P4592 旧面板都没有。主实验 12960 格，已开封。41 种保留未动。
- [共享矩阵](tests/gpt5/result/p4593/competition.json) 固定排列 27→9 比名型总分降错 53.82%，未胜秩二。换锚点 30 科全败。[换序](tests/gpt5/result/p4593/equiv.json) 的无标签固定线性等变映射对未见块只能加法，纯交互为零。停止解释 W 为无序共享语义算法。仅嵌入 B8 因子联合预报较词形 +0.59% 跨零。
- [B8](tests/gpt5/result/p4593/heads.json) 末问位质量配平 H39/19/36/22/38 重建局部交互降错 91.54%。[追加因果](tests/gpt5/result/p4593/follow.json) 恢复这五头仅改首选 15/2160。B34 末问位恢复 Up 改 235 格，Gate 62 格。Up 绝对降错 43.95%，[归一化](tests/gpt5/result/p4593/relative.json) 后 4.74% 跨零，勿当作误差单一起源。下一轮检验独立换序等变的非线性配对，逐步撤掉 27 格，直接预测五头中心化乘积。新样本联合干预 B26–31 再读取与 B33–35 Up、Gate，匹配幅度，按同色错物和例外作保护。其余阶段边界不变。

## 157. P4594　颜色知识整体机制辨识方案 [2026-12-23 03:36]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L12106) · [核心拼图与方案](tests/gpt5/result/p4594/README.md)。本轮资料与理论审查，未做新实验，最近实测仍为 §156。D=HYH 是跨干预的观测表，不能当成单次前向状态。B8 问位五头恢复保留后续物名重读，局部重建率不衡量信息起源。RDC 主体和长期边界未改。
- 先核对共同样本、行为和对照。用相同预算比较词形属先验、提问状态继承、后续重读、两路加法与条件交互。以相反颜色来源交叉提问状态和名段缓存，预测未见联合干预、同色真错异名和保护损失。区分模拟可读、因果与持久编辑。旧数据只作发现，41 种仍未用。不重复分段扫描。下一轮冻结完整候选及差异最大的条件后再决定补采。

## 158. P4595　提问状态和后续物名读取交叉验证 [2026-12-23 04:02]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L12198) · [报告](tests/gpt5/result/p4595/README.md) · [清单](tests/gpt5/result/p4595/final.json) SHA256 20435ea39b3673482e68d118279b4bc8f6663974778a7688cefce2d8c2a6a89e。离线 Qwen3-14B 串行两轮 24992 条 hs20 分支，五种预测先封存，数值复算一致。复核 tests/gpt5/p4595_audit.py final。未更新客户端或长期规则。
- [主验证](tests/gpt5/result/p4595/scores.json)为新科相对本轮开发 33 科 330 对。稳定异答的 99 对共 198 次冲突中 184 次跟后续名段，5 次跟提问，9 次其他，均对目录子组 73/78 跟重读。[四角分解](tests/gpt5/result/p4595/examples.json)末端 96.50% 为名段主效应，分母仅为四格内变动。不能定位参数存储。有效同色对照只有 7 科，跨名未决。
- 五种生成器八项确认均未过，事后开发均值优于全部模型。[H4 误差](tests/gpt5/result/p4595/errors.json)共同水平 77.82%、重读差 20.69%、交互 .13%。给两端后标量混合不胜复制重读方，约七成残差在线外。下一轮从完整多位置预测共同水平和有符号重读差，按整科交叉拟合历史，先胜开发均值及词形。停止单标量调权和只扩交互阶数。当前表已开封只供发现，本轮 41 种保留未动。

## 159. P4596　整名状态压缩可行，提前生成未过 [2026-12-23 05:31]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12272) · [报告](tests/gpt5/result/p4596/README.md) · [本地清单](tests/gpt5/result/p4596/final.json) SHA256 1db151677fb80cb243dbd20fd66c422ca7a9912ffe6230cc090e7e4ab0c43430。离线，未改客户端与权重，未用 41 种保留集。P4595 旧配对换问法。Qwen3-14B 原生物名全片与七问位 hs8/14/20/26/32 已存 dev1、test1，pos.npz 与 rows.json 回查。核验 tests/gpt5/p4596_confirm.py 和 p4596_verify.py final。
- [主验证](tests/gpt5/result/p4596/result.json) 33 科 330 对。真实 hs20 每位置 2048 个共用方向送回后续层，C/M 降错 98.68%/98.62%，首选复现 94.92%。同题[细化](tests/gpt5/result/p4596/refined.json) 1638 维过逐项、1843 维过保守规则，仅候选。纯输入估 hs20 后预报 C/M 降错 1.34%/.13%，八项均未通过。旧问法同题真实 M 能迁移，真错异名仍未决。
- [救援](tests/gpt5/result/p4596/rescue.json) 仅补真实物名对仅补问位，首选复现 84.73% 对 62.03%，末片与前片无稳定胜者。下一步优先从已有原场辨识 hs8→14→20 对后续有用的跨片增量，比较有符号 M 和共同 C、均值与直接嵌入，保持同属同色错物。停止只提全坐标拟合或同面板反复搜秩。当前表已开封，补测需独立确认，长期规则未改。

## 160. P4597　同一组方向能救花色，预测差异未救回 [2026-12-23 05:58]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12382) · [报告](tests/gpt5/result/p4597/README.md) · [清单](tests/gpt5/result/p4597/final.json) SHA256 27499eb9d49a3344f52c97b9323cf35e5f64f8f379c3429d39d67b9372903d65。Qwen3-14B，P4596 面板新问法，旧样本，41 种保留未动。全程离线，未改权重、客户端与长期规则。本地核验 tests/gpt5/p4597_verify.py final。
- [主试验](tests/gpt5/result/p4597/result.json) 开发 870 名称 4815 片，hs20 颜色梯度基见 grad1/local/basis.npz。33 科 330 对保持真实问位，逐片敏感 64 维占差分能量 4.08%，反向置换损伤 85.88%，错物补真实差异降错 88.39%，六个对照比较通过。256 维整名压缩对 PCA 两项未过。第 4 对蓝白恢复，第 22 对损失增大。不能推断 64 维足够保存事实。
- [逐片递推](tests/gpt5/result/p4597/state.json) 纯输入经 8→14→20，对共同 S 和差异 D 相对复制降错 74.19% 和 20.41%。敏感 256 维 D 仅 13.57%，不胜直达。C/M 提前预测八项未过。[开封补测](tests/gpt5/result/p4597/bridge.json) 64 维真归零损伤 20.71%，补联合预测差异降错 −.19%，66 组同色错物补真异名 +9.73%，两项跨零。已存 cross1/local/questions.npy 与 P4596 对应名段，勿重采。
- 下一阶段按开发科交叉拟合逐片有符号系数与跨片读出，敏感方向只用开发数据提取。比较真实 hs8、真实 hs14 和纯输入，先封存再以新科新问法双向净救援验证，保留同位、直达、反号和同色错物。停做同面板调秩、统一倍率及把共用方向解释为跨名身份。

## 161. P4598　新科复用敏感方向，动态预测未过净救援 [2026-12-23 06:39]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12452) · [报告](tests/gpt5/result/p4598/README.md) · [清单](tests/gpt5/result/p4598/final.json) SHA256 d81002ddfbdb492d3bd28ed92350c17048d45f2024add077f9dc14ea0a4e5388。Qwen3-14B 离线。固定 P4597 开发 64 维基，评估科与该轮两组均分离，72 科 618 种 998 名称两新问法，含历史出现物种。未动 41 种保留、原权重、长期规则、GLM5 记录或客户端。复核 tests/gpt5/p4598_verify.py final。
- [主结果](tests/gpt5/result/p4598/result.json) 53 科 345 对。真实差异救援降错 85.87%，敏感半差归零损伤 18.72%，等幅随机 .16%。动态从输入预测系数降错 8.18%，未胜固定历史 9.36%。真实模型预测救援 3.82% [−.21%,7.37%] 未过。两问都正确子集仅 25 对。364 组同色跨名总体 +17.22% 未过，同属 187 组仅 +1.54%，三名等长且同属 17 组 7 科。勿把跨属或位置变化提升当成个体识别。
- [补测](tests/gpt5/result/p4598/relay.json) 真 8 递推救援 25.34%，真 14 为 71.66%，较各自直接复制多 9.83、10.34 点。真实首片单补 1.32%，余片 85.84%。后验诊断不能作纯输入预报。已存 test1/local 逐片 hs8/14/20、问位及 26/32/40 分数，配 panel.json、pred.npz、gates.npz、teacher.npz 和 relay1/local/scores.npz 复用。
- 下一步固定 hs8，预测 B8–13 跨片新增量，对照零增量、同位、打乱和真增量，统一后续计算，对比固定和共同演化问位。在独立留出验证净救援及同属同色保护。停止同面板调秩、统一倍率和开封选赢家。

## 162. P4599　固定 hs8 的跨位置计算与联合救援 [2026-12-23 07:52]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12544) · [报告](tests/gpt5/result/p4599/README.md) · [清单](tests/gpt5/result/p4599/final.json) SHA256 4443b48bde88b9fabc4b9614653fbd25e01901275b4fc6b96e1c1a25af787463。Qwen3-14B，离线串行 test1、law1、factor1 已完成，本机复算通过。复用旧 53 科 345 对，新后缀，另 31 科同色错物 80 对。保留集未动，未改权重或客户端。
- B8–13 对均值钳制，原模型末位 11 色分数误差相对全关恢复。只补名 98.01%，只补问 2.56%，平均边际 P/V/Gate/Up 为 4.75/7.44/43.47/44.34%。消去前片→后片与物名→问位写入差异分别损伤 12.01%、0.86%。双正确仅 34 对，同色错物只补名也恢复 97.79%。不作跨名身份判决。
- 动态核补 D 降错 8.19%，未胜固定历史。探索性原权重六步成对递推，真实 hs8 出发，对真实共同量加入口差异基准，纯一阶自由预报降错 −65.86%，加四项修正 +81.28%。只补 RMS 差异均方和门控乘积的名段新增差异降错 90.05%，未测两项简式终点。第 25 对第二株在自由预报中首选橙，换回真共同量变黄。详见 account、sensitivity、factors 结果。
- 下一步冻结两项与四项对照，拆开残差与 Q/K 归一化贡献。新科无标签配搭、同目标换搭档、真 hs8 与词嵌入生成入口交叉，预报末端行为并做同色错物及真异名双向保护。若依赖指定搭档则停称单物规则。第 17、18 条不变。

## 163. P4600　跨参照自由递推与 RMS、门控分离 [2026-12-23 09:17]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12642) · [报告](tests/gpt5/result/p4600/README.md) · [清单](tests/gpt5/result/p4600/final.json) SHA256 2dba0ce593f3b607e9a68f3ee3e3a74bc07f0012956010e6adc7d3c8a4399267。Qwen3-14B 离线，64 个相对 P4595–99 新科，104 种、两套新模板、三名型与片数匹配参照，未按颜色配对，41 种保留未用。test1 公共前缀超差，test2 改独立前缀原生计算，逐层误差 0。原生 hs0/8/14 两次哈希一致，保留 test2 副本。核对 p4600_verify.py test2 final。未改权重或客户端。
- 真 hs8→14 完整式行为降错 84.90%。去残差与头内 RMS 修正分别损失 42.05、2.03 点，去 dG⊙dU 与 dG⊙U 损失 47.78、59.32 点。原两项简式非劣未通过。词嵌入自由起步时完整式 −16.03%，探索性两端精确 SiLU 为 90.46%，再精确 RMS 为 97.02%。均用原权重和 B14–39，未证明压缩或跨名认人。
- 最佳探索式三参照同首选 92.06% [86.46,96.88]，下界不足 90%。208 提示中 17 个随参照改变。无方法通过完整稳定性门。chulta 为原式失效实例。原生双问正确仅 43 种。不要靠入口差异均方单值选参照。复用 scores、field、geometry、tails、cases 及 test2/local。
- 下一步在独立目标和参照上交叉精确 SiLU 与精确 RMS，补单独精确 RMS，早晚窗口交叉，按门跨零与尺度预测双端求值必要性，测固定预算下末端误差、成本和漂移。若只在近原生计算量有效，停止声称压缩。第 17、18 条未变。

## 164. P4601　研究路线调整，优先跨名干扰预报与同色双向保护 [2026-12-23 09:47]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12719) · [路线与判据](tests/gpt5/result/p4601/README.md)。只读复核与计划，未运行新实验、未改客户端与长期规则。AGENTS 第 17、18 条不变。本节更新 §163 的优先级。
- 第一项清点 P4585 合格双名同色对与 P4598 材料并按科隔离。只用 grad2、combined、step3、reload1 等有效版。edits.csv 第 6、13 列同名，须分开读取。P4585 已做双向学名教学及重载，四臂各自 0/26。新增价值在盲报未教真名与错物的有符号差、多问法保护、独立重载验证。区分受体真梯度校准、从名称自主预报和双向全通过。
- 建议 50% 读写与保护、30% 颜色域内迁移和覆盖、20% 一次预算受限的公式交叉复核与第二模型。复用 P4471、P4563、P4595–4600。P4600 已换参照，所有方案未过完整稳定性门。GLM5 线 P4571/72 均用 Qwen3-14B，GLM4-9B 需另行冻结验证。无新证据不重复旧实验，不启重量、推理或其他属性。
- 若只提高输出复现而未改善跨关系迁移与编辑预报，停止同路径精度优化，改用颜色域受控学习前后对照。41 种保留集不默认开封。

## 165. P4602　同色双向保护与干扰预报 [2026-12-23 10:14]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12767) · [完整报告](tests/gpt5/result/p4602/README.md) · [预报](tests/gpt5/result/p4602/forecasts.csv) · [逐题变化](tests/gpt5/result/p4602/edits.csv) · [本地校验](tests/gpt5/result/p4602/final.json)。Qwen3-14B 原快照，grad1、reload1，9 臂 1,818 个独立增量，零更新回放差 0。离线跳过中心，未更新客户端和长期规则。第 17、18 条不变。
- P4585 双名两问均答白 82 对 24 科。P4598 严格筛选 169 个组合、无物种重复 19 对 8 科，后者单列。已开封，新增第三问也已测，41 种保留未动。小步四问比一问保护降低未约束近邻漂移 .01957 / .00494，两组调整后显著；真错俗名差的增益 .00229 / .00105 均未过门。完整受体梯度预报小步真错差很准，hs[8] 六余弦未稳胜基线。
- 投影后学名教学梯度能量剩 12.4% / 9.9%，俗名差分梯度能量仍有 97.0% / 97.9%，两者平均绝对余弦 .054 / .051。只限 B19 down 局部几何。强步四问教学首选成功 65/164、23/38，俗名改问均无新色胜过原色。全部强步双向严格成功 0/82、0/19。别名补教和范数下界只做一阶探索。
- 下一步复用本轮核与因子。按名段与提问拆开输入相似性和下游敏感度，预报多色竞争、真错差与近邻损伤。对照只教学名、正确别名配对、打乱配对，固定总范数比较分步重估。停做仅加剂量或只用整名均值认人的重复测试。不得以真受体导数或显式双名监督替代自主预报。

## 166. P4603　下游敏感度与异名学习 [2026-12-23 10:42]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12865) · [完整结果](tests/gpt5/result/p4603/README.md) · [逐方向](tests/gpt5/result/p4603/pairs.csv) · [路径钳制](tests/gpt5/result/p4603/clamp.json) · [校验](tests/gpt5/result/p4603/final.json)。离线 Qwen3-14B，继承 §165 全部已开封材料。grad1、reload1、path1、clamp1，606 份等范数方向内对照。初版钳制汇总维序错误被拦截，修正版以绝对题序复算。未动中心、客户端和长期规则。第 17、18 条不变。
- 主组与小样本复核分别为 82 对和 19 对。未教俗名改问和第三问，正确配对较单教的真错差增 .342 / .365，错配则反向。独立紫橙小扰动未增强跨名传递，不得宣称身份形成。正配只有 ERKU 改蓝保 ERBE6 一次过六目标十保护，反向失败。全部条件严格双向 0/82、0/19。多色目标仍有第三色超越。
- B26–31 V 占物名位置反传导数投影 66.4% / 63.1%。探索性原模型干预仅将该窗问句所读整段前缀 V 恢复至更新前，正确与错误配对优势下降 39.1% / 32.5%，只恢复 K 为 3.8% / 4.2%。局部预测高估幅度。hs[8] 估计两个位置矩阵再相乘未过门。复用本轮按位置内积与导数，勿只重做整名均值。
- 下一步把只学名称关系与随后只教学名颜色分开，配等曝光错配与无关联对照，俗名全留出。分名段与前缀模板预报逐头 V 改变及 QK 选择，用独立科与新问法验证 K/V 恢复损失。等预算比较分步重估与单步的多色竞争、双向精确保护。41 种保留集未动。

## 167. P4604　先学名后学色 [2026-12-23 17:17]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L12986) · [方法与反例](tests/gpt5/result/p4604/README.md) · [分方向](tests/gpt5/result/p4604/edits.csv) · [预报](tests/gpt5/result/p4604/routes.json) · [分解](tests/gpt5/result/p4604/split.json) · [校验](tests/gpt5/result/p4604/final.json)。Qwen3-14B 离线，101 对无色名称对齐，每科取一对做学名独教，24+8 科旧材料新干预。只用 assoc2、grad2、half1、test1 及探索 split1。初版错置名称系数，assoc1 与 grad1 作废。未改基础权重、中心、客户端和长期规则，第 17、18 条不变。
- B7 逐对独立秩一关联，B19 只教学名。主组正配对零更新的俗名区分增量蓝 +.080、紫 +.064，六个比较均过门，目标自身也改善。外组两色区间跨零。相同累计范数下两步重估使主组六问命中增 27.78、25.69 个百分点，保护改善未过门。ERKU 改蓝由 3/6 到 5/6，反向改紫误伤 ERKU。无单方向同时过六目标十保护，双向 0/24、0/8。
- hs[8] 预报关联引起的 B26–31 物名均值 V 变化较零预测降误差 7.50%/9.33%，QK 物名注意力份额反而增误差 4.35%/1.68%。局部八格分解，Q 与物名 K 分别占主组 47.9% 和 49.6%，外组 36.7% 和 63.1%。加权读出变化中旧选择乘内容变化占 73.0%/70.5%。不能当行为因果份额。
- 下一步封存逐片 V、问句 Q、物名 K 联合预报，做原模型分项恢复，检验别名与邻株梯度差能否预测改色。比较单份参数同时学多对和逐对学习，补齐错配与无关联两步及远邻保护、从输入重载。勿重复仅强化几何对齐。41 种保留集未动。

## 168. P4605　多物体共同学习 [2026-12-23 22:17]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13054) · [研究报告](tests/gpt5/result/p4605/README.md) · [每对结果](tests/gpt5/result/p4605/edits.csv) · [局部上限](tests/gpt5/result/p4605/bound.json) · [真实漂移](tests/gpt5/result/p4605/risk.json) · [复核](tests/gpt5/result/p4605/final.json)。离线 Qwen3-14B，P4604 已开材料。有效 share1、train1、test1、learn1、replay3。replay1 路径错误、replay2 FP32 累加超差均无行为结果，重载改用双精度累加，完整输入 ERKU 对回放最大误差 .000137。未动客户端、基础模型或长期规则，第 17、18 条未变。
- 101 对一份 B7 关联增量，在固定 32 对换前缀上，独立相加相对平方误差 3.611，联合 .209，联合等范数 .269。hs8 跨问法预报仅逐片 V 在主组过门，较零降误差 7.49%，外组 +8.72% 未过校正。原问 Q 看似可报却不胜同模板均值。换问法同属 A−B 差分仅 V 有改善。参见 forecast.json、diagnostic.json、offset.json。
- B19 每份同时改 32 株为蓝或紫，双向各从相同起点独立做。八步原问 64/64，六目标逐题 65.36%，未教俗名改问 35.94%，保护损伤 366/640，额外 16 对损伤 369/512。10 方案严格双向均 0/32。ERKU 改蓝两步 6/6 但伤 5/10，八步 2/6 伤 9/10。初始单位步受保护最弱增益上限约 .041，末步前升到 .199/.224，但一阶预计保护分差 RMS .0024/.0021，实际 10.79/8.95。共 160 条保护错误转到另一批目标色。
- 停止只加固定步数。下一轮以相同批次对比固定步、按实际漂移收缩的信赖域、多色保护与二者联合。已达标对象停止持续拉升，额外保护从未学习关联的实体，重排批次独立复验。预报聚焦问法公共项之外的逐片 V 到加权读出。41 种保留集未动。

## 169. P4606　自适应步长、多色保护与跨批次知识干扰 [2026-12-24 00:34]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13148) · [报告](tests/gpt5/result/p4606/README.md) · [双向结果](tests/gpt5/result/p4606/edits.csv) · [动态梯度](tests/gpt5/result/p4606/path.json) · [跨批](tests/gpt5/result/p4606/batch.json) · [回读](tests/gpt5/result/p4606/final.json)。离线 Qwen3-14B，seed1、train1、eval1 完成。原始分数回放最大差 .000462，首选差异 0。复算 score 后须跑 p4606_batch.py eval1 修正 teacher 时间轴，已在最终文件修正。未动客户端、基础模型、GLM5 台账或长期规则，AGENTS 第 17、18 条不变。
- 复用 P4605 的 32 对及 B7 关联，共享 B19 两副本各教 32 株。固定步单色→双色，目标 179→200/384，保护损伤 209→203/640，学色阶段未监测的 384 题相对 B7 改答却 163→172。自适应双色 28/384、43/640，外部未学名 64 种改答 110/512。全部条件严格双向 0/32。ERKU 固定双色六问皆蓝，邻株 ERBE6 学名三问都保白，俗名三问全受损。
- 固定双色同对梯度余弦从 .928 到第四步前 .189/.245，不同新色之间从正转负。自适应双色仍 .768/.884，按步预测教学分差误差 1.200→.426，但保护预测不胜零。甲后乙与乙后甲终点 67/384 个目标答案不同，先学批命中数不变却分别丢 1、2 题，实际剂量不同。对照见 paired.json、cost.json、flips.json。geometry.json 的 gain 含两种口径，改读 path.json 分列。
- 下一阶段比较保原答对十个竞争色的领先幅度与双色零导数，封存试步曲率对未测剂量的预测，按相同实际路径、试探成本和可比教学命中重排多批次。停止只缩步，41 种保留集未开。

## 170. P4607　十一色竞争边界、曲率外推与等预算交叉学习 [2026-12-24 01:53]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13224) · [报告](tests/gpt5/result/p4607/README.md) · [配平](tests/gpt5/result/p4607/joint1_score.json) · [部位拆分](tests/gpt5/result/p4607/parts.json) · [动态预报](tests/gpt5/result/p4607/train1_prediction.json) · [哈希](tests/gpt5/result/p4607/final.json)。Qwen3-14B 本地执行 seed1、train1、eval1、match1、joint1、floor1，120 项回读，未改基础权重、客户端、AGENTS 长期规则或 GLM5 记录。第 17、18 条不变。
- 32 对旧面板，每份 2×2.40。同一对先学相对待学的梯度余弦低 .043/.045，两划分主要来自梯度核变化，主试验教学原问仅 0–4/64。四成试步外推保护分差二阶 RMS .610，比例 .575，二阶检出 8/8 但误报 34。保留八成原余量超出起点线性预算，首步仅要求领先 .10 后命中 8→24/128、损伤 27→102/2560，含重复材料。
- 两批单独十档配平仍欠学习。追加 P4606 共用复习方向后两套划分均在路径 10.8、教学 47–51/64 达到可比门，单独复习 6.0 已有 52/64。丙丁互换共同成功 44 个方向里保护相差 83 题，其中 78 题是改 B 方向的叶色，邻株花色只差 5。所有方案严格双向 0/32，不能用局部梯度分离替代身份绑定。
- 下一步用目标新色对各对手的实际领先量联合保护原答，预报首次越界，按邻株花色、两株叶色、外部损伤逐项配平，交换 A/B 与词形查方向效应。停做单纯提高第二批剂量。41 种保留集未动。

## 171. P4608　编辑路线复盘与下一步判据 [2026-12-24 02:25]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13330) · [P4607 原报告](tests/gpt5/result/p4607/README.md) · [双向交互图](tests/gpt5/result/p4607/color-margins.html)。仅复核，未开新试验或保留集。AGENTS 第 17、18 条不变，精确改色仍为验收目标。连续编辑为 P4602–07 六轮，最近三轮共享 32 对。十一色两批保护 RMS 比例 .575、二阶 .610，二阶检出 8/8 误报 34。丙丁共同教学成功组的 78 道叶色差异不跨划分稳定。
- 优先做未见科的跨名干扰预报。B7 正配、错配和无关联学习交叉 B19 只教学名颜色与零更新，比较真俗名相对同色错物的净变化和绝对增益，验证阻断与恢复，按方向拆邻株花、两株叶和外部改答。同步恢复 P4601 颜色域迁移和 GLM4-9B 可比行为校准，50/30/20 为资源建议。
- 停止只调步长、顺序、余量。旧面板最多一次目标与保护双侧逐色不等式求解及首次失守预报，不能阻塞上述工作。若只有欠学习保护或同预算同学习仍无双向且未减独立损伤，停该参数化。41 种继续保留。

## 172. P4609　跨名学习、输入与敏感度及 GLM4 迁移 [2026-12-24 02:53]

- [本线记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13355) · [报告](tests/gpt5/result/p4609/README.md) · [主结果](tests/gpt5/result/p4609/summary.json) · [来源拆分](tests/gpt5/result/p4609/source.json) · [覆盖](tests/gpt5/result/p4609/more1/coverage.json) · [审计](tests/gpt5/result/p4609/audit.json) · [97 项清单](tests/gpt5/result/p4609/final.json)。两模型 CUDA 串行，本机离线，qg1 路径索引错误由 qg2 断点恢复，首次前向复算逐值一致。AGENTS 第 17、18 条未变，未动客户端、原始权重或 GLM5 记录。
- 32 科旧面板，B7 正配均可改变 hs8 几何。Qwen 正配对反配 J +.00867，Holm p=.0356，对零 +.00221、对等幅 +.00185 均跨零。正配 34/64 教学，208/384 邻花改答，0/256 叶改答，严格双向 0/32。GLM4 原面板仅 1/32 合格，扩查 101 对仅 2 对合格，不能判跨模型身份差异。
- Qwen 零关联原问首位置占 B19 输入能量中位 97.43%，敏感度 .0857%。只留首位梯度邻花仍改答 100/384，去掉后 73/384，但教学降至 12/64。整株高复用低干扰筛查零命中。外 8 科校准后逐位置核 RMS .573、敏感度 .759、输入 .960，不能代替浅层预测。
- 下一步独立校准两模型的同色双名和部位材料，控制无信息前缀与距离，预报首位、物名、后缀跨位置有符号贡献和有限步非线性，按同等实际学习量验证。停做旧面板 B7 单方向配对加 B19 单层教学调参。41 种保留集未动。

## 173. P4610　首词元巨大激活、可迁移的公共计算与干扰预报 [2026-12-24 05:17]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L13425) · [报告](tests/gpt5/result/p4610/README.md) · [逐对结果](tests/gpt5/result/p4610/results.json) · [共同与差异项](tests/gpt5/result/p4610/contrast.json) · [跨模型材料](tests/gpt5/result/p4610/combined.json) · [审计](tests/gpt5/result/p4610/audit.json) · [78 项清单](tests/gpt5/result/p4610/final.json)。本机离线，两个模型 CUDA 串行，2048 项响应与 112 个梯度比较复算最大差 5.26e−6。未动客户端、基础权重或 GLM5 台账，AGENTS 第 17、18 条未变。
- 首位无历史竞争。Qwen 原问 B6、B19 首位占 MLP 乘积能量中位 99.9945%、97.43%。731 在 B6 入口主要调 RMS 尺度。阻断首位 6972 再补 731 不能恢复 11380，补 731、1016、2994 后两组各 128 个词元均入自然 ±10%。三项跳层直算败给常数，停用。
- 旧 32 科新前缀 Entry，借 Index 的三项写入后同一 B19 更新响应偏差 RMS 2.822→.113，原答翻转 8→0。阻断误差 98.09% 来自两株共同移动。救援后目标与邻株仍 +4.128/+3.959。只恢复 11380 不能修复 Index 端点。外 8 科新前缀 hs[8] 预报敏感度 RMS .143 胜嵌入但对角色区间跨零，实际干扰 .817 劣于角色 .781，真错俗名差 .394 劣于零 .287。
- GLM4 新测 2476 问，两起始位置能量峰 B38/B4。共同合格 108 问含双名花 2 株、部位 25 条，合并旧材料共 8 株双名、2 对同属同色，仅供校准。下一步分离后续位置读首位的分数与 V，分别预报有符号共同项及差异项，检验同等学习量下邻株保护。GLM 按原生位置独立做消融与救援。41 种保留未开。

## 174. P4611　首位的动态读取、差异化与 GLM4 双标记因果复核 [2026-12-24 05:50]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L13531) · [报告及命令](tests/gpt5/result/p4611/README.md) · [Qwen](tests/gpt5/result/p4611/qwen.json) · [更新来源](tests/gpt5/result/p4611/source.json) · [GLM](tests/gpt5/result/p4611/glm.json) · [剂量](tests/gpt5/result/p4611/dose.json) · [换问复核](tests/gpt5/result/p4611/audit.json) · [75 项本地清单](tests/gpt5/result/p4611/final.json)。串行离线，glm1、glm2 批量精度检查中止，glm3 同题同批核对通过，未动客户端、基础模型和 GLM5 台账。AGENTS 第 17、18 条不变。
- 32 科旧面板新前缀，首位 6972 阻断后 Δm 偏差 3.017，补 K 2.930，补 V .872，补 KV 与反向重建均闭合。只补 B20–39 得 .444，但屏蔽首位 B19 更新后误差降幅只余 2.22%，不可作自然身份解释。外 8 科 hs[8] 预报 C/D 未过门，题长 31–36→21–23，见 shift.json。
- 同色同属等长 24 对逐头逐位置交换健康首位份额。两种换问平均 D（本株与邻株响应半差）.0892→.0524，24 对均降，原答 96/96 不变。只换首位分数 .0912，只换其余位置竞争项 .0572。选择差异可经其他位置竞争产生，不能推成跨名身份。GLM4 108 问 B4/8833 分支未分清，B38/4131 补 K 优于补 V，等长度换方向仍受损。
- 下一步按物名前、名内、后缀拆开竞争项，交叉受体 Q 与各组 K，等长真异名对同色错物。科、长度与问法分开留出，预测份额与有符号内容差。停止旧范数跨长度外推。按同等实际学习量复核保护，41 种仍保留。

## 175. P4612　首位竞争的物名来源与跨名教学对照 [2026-12-24 06:23]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L13667) · [原理与复算](tests/gpt5/result/p4612/README.md) · [逐对图](tests/gpt5/result/p4612/competition.html) · [本机审计](tests/gpt5/result/p4612/audit.json) · [66 项清单](tests/gpt5/result/p4612/final.json)。离线，Qwen3-14B 六批串行，旧花色面板新前缀和新干预，保留 41 种未开封。未归档或异机复现。AGENTS 第 17、18 条范围不变，未动客户端。
- 以 B19 固定更新下教学株与邻株的目标分差变化半差 D 作读数。B7–39 将非首位 L 按键位置分成背景、物名、名后，区别于 P4611 查询位置分组。22 科合格学名 D=.07814，换物名组 .05601，全部换入 .05455，补回物名 .07706。物名 20/22 同向，Boraginaceae、Solanaceae 反向。提问贡献小，背景跨零。单独换 Q 或 K 不足以解释联合均值，但交互区间跨零。抹去三组株间差 .06939，仅补物名 .07786。不可当成编辑成功率。
- 37 对 18 科跨名，真减错 D 学名给俗名 +.00748，反向 −.00141 跨零。供体固定为教学前 +.00022，反转所教株 −.00699。仅手工对准供体时转移更新信号不足以证明自主识别。四名等长仅 5 对合格，俗名阳性对照弱。
- 按科四折封存预测，物名组水平胜词袋加长度，等长株间总 L 差误差 .17314 劣于零差 .16051，D 及置换损失未胜均值。下一步交叉教学名与俗名，配平学习强度，去掉外部配对，独立反转教学方向。预测逐片匹配残差、首位份额、值差与下游敏感度乘积。若仍仅能预报组水平或依赖正确供体，不扩同类交换。

## 176. P4613　语义场的可识别性与跨问预测设计 [2026-12-24 06:30]
- [理论复核与方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L13759) · [两路线同核反例](tests/gpt5/result/p4613/routes-and-gradients.html)。本轮仅讨论及元数据核对，未采集、未新算实验统计，未开 41 种保留集。P4612 仍为最新实测。AGENTS 第 17、18 条不变。
- 梯度内积 G 可以预报小步串扰，相同 G 能对应相反的读取路线。保留有向前向递推，学习干扰从同一递推求导。P4609 qg2/gg1 的 metrics 每对 7 指标×4 关联处置×16×16，花问仅 q0/q1/q3，q2 是叶问。沿三种花问中心化秩至多 2。P4607 joint1、train1_decomp 不能当额外问法。
- 下一步旧数据先核对两株差分梯度跨名跨问的内积、共同与差分交叉项、实际步长及有限步误差。再从输入封存预测物名竞争、值差、敏感度与未教株泄漏。原模型交叉教学名与俗名，测试不用正确供体。真梯度只胜小步先查竞争者切换与曲率，真梯度胜而输入败再查敏感度生成。不以谱陡判语义或以谱平判新数学。

## 177. P4614　颜色机制图谱可比性审查 [2026-12-24 06:51]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L13802) · [11 条摘录与缺项](tests/gpt5/result/p4614/atlas-draft.json)。理论评审，非新增模型结果。P4612 仍为最新实测，P4613 的 T_rs 未复算。未动客户端和 GLM5 台账，AGENTS 第 17、18 条不变。
- P4599 真 hs8 入口加原生后段，补真实共同量时十一色降错 93.02%，共同量也生成时 81.28%。第 25 对第二株仅换共同量即可从橙改回黄。分支贡献、四格能量、64 维救援和 P4540 的两个不同分母不可拼成统一总分。T_rs 对称，不能标作路由边。
- 先在颜色内部做换名、换问、花与叶及同色邻株对照。按候选预测分歧在开发集选干预，按科和问法独立验证逐题十一色响应、有符号干预变化和保护损伤，再汇总。Goodfire 已有神经元群必要性与限定充分性检验，可吸收。高度、尺寸、重量、推理仅作后续方向。

## 178. P4615　花色神经元群、跨名梯度及有向路由 [2026-12-24 07:09]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L13829) · [报告](tests/gpt5/result/p4615/README.md) · [逐题](tests/gpt5/result/p4615/plants.csv) · [原生编号](tests/gpt5/result/p4615/nodes.csv) · [联合表](tests/gpt5/result/p4615/network.csv) · [65 项清单](tests/gpt5/result/p4615/final.json)。旧题新干预，4 批 Qwen CUDA 串行，GLM4 只复算旧核。本机审计通过，未独立复现、未中心归档。AGENTS 第17、18条及客户端不变，41种仍保留。
- P4609 的 32 科同学名换问差分梯度余弦 .579，换俗名 .018。实际有限步半差零预测 RMSE .25168，T 单独 .24984，共同×差异 .19860，合并 .19859。主要收益在两教学方向的不对称，换前缀后收益区间跨零。
- P4612 前12科白改蓝学名24问发现，后20科160问验证。B8–13 名段每层128单元消融十一色 MSE .57083，活跃 .03280，等写入幅度 .18273 对 .03176；同名换问补回 .02284。末片异名对错物优势 .01785 跨零，14科合格子集双向未同时过。B14–19 12个名→问头对活跃未通过，不当主干。B19 同更新下等幅候选相对活跃多损失 D 学名 .02287，俗名 .00220 跨零，C 亦下降。
- 后续锁定群不重选，配平颜色、词长、问法与教学量，交叉教学名及俗名，比较整名与末片及无指定供体的自主寻址。区分 B20 后重读与状态继承，预报共同×差异和竞争色切换。不能用同名救援代替跨名身份或精准编辑。

## 179. P4616　整名救援、交叉项预报与后段重读 [2026-12-24 07:33]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L13923) · [报告](tests/gpt5/result/p4616/README.md) · [768 单元](tests/gpt5/result/p4616/units.csv) · [51 对](tests/gpt5/result/p4616/pairs.csv) · [408 题](tests/gpt5/result/p4616/items.csv) · [16 格反例](tests/gpt5/result/p4616/boundary.json) · [70 项清单](tests/gpt5/result/p4616/final.json)。Qwen3-14B FP32 CUDA 四批串行，旧物种新前缀，41 种仍保留。已核验本机回放，未独立复现或中心归档。AGENTS 第 17、18 条、客户端与 GLM5 台账不变。
- P4615 固定 768 单元每组 192 个，等幅消融仅共同组对应效应过校正。20 科 51 对，整名同名换问 L=.02079，真异名 .48796、错株异名 .48631、两异名均值 .44727。真异名救回原对变错的 23/57，另损 20 道。23 对匹配子集只在学名受体有单向线索。停做原样异名搬运和按排名再切群。
- P4602 全 32 科四折封存，用他科旧边界预报新前缀 B19 的共同×差分 M，留出 20 科学名/俗名 RMSE 12.49/7.80，零 11.76/7.65。事后强度与角度分解可还原封存预报，俗名两项误差相抵。勿将同对旧 M 或真实梯度当入口预测。
- 全群消融后，单损 hs[20] 问位继承 L=.01680，单损三段物名重读 .49138，联合 .56441。B26–31 分得本干预损失 70.5%，非存储份额。57 道受损中 21 道任一单项均不触发。第 53 对俗名 q3 最小错答掩码 5、6。复用 capture1/h8.npy、roles1/states20.npy 和 late1/scores.npy，先比主效应与交互对未见题翻转的预报，再联合预报梯度强度及方向。未通过跨名双向及均值对照前不宣称个体编辑。

## 180. P4617　多路径联合竞争、梯度及自主寻址 [2026-12-24 07:55]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14025) · [报告](tests/gpt5/result/p4617/README.md) · [掩码](tests/gpt5/result/p4617/masks.csv) · [梯度与教学](tests/gpt5/result/p4617/teachers.csv) · [双向判据](tests/gpt5/result/p4617/binding.csv) · [绝对增量](tests/gpt5/result/p4617/absolute.csv) · [72项清单](tests/gpt5/result/p4617/final.json)。Qwen3-14B 四批 CUDA 串行。旧 32 科新 q4，主报后 20 科 51 对。未开 41 种，离线本机复算，未独立复现或中心归档，AGENTS 第 17、18 条及客户端不变。
- P4616 四个单损已知时联合 11 格相加 MSE .004497、二次 .004036，后者 F1 .9907 与线性修正相同，108 个翻转只涉及 3 科 15 题。仅嵌入联合核 .39943，梯度强度半差、方向半差、M 均未稳定胜词形及零差。三四项组合补实测掩码 6 后 MSE .007919→.003000，另计预算。第 75 对学名最小触发 5、6、12，拟合漏 12。
- B19 单名更新对同属同色邻株的跨名平均优势虽正，学→俗及俗→学分别仅 1/51 双向相对胜出且无交集。一阶条件 T>|M|，T=教学半差与接收半差内积，M=教学共同与接收半差内积。需真梯度，非嵌入预报。追加等参数范数、教学端有邻株的差分更新后，双向相对胜出 34/51、38/51，再要求两次真异名均向目标上升仅 2、3 对。四组双向异名实际改色并保护邻株全零。
- 下步提前预测掩码 6、T、M 和两次绝对目标增量，比较嵌入、真浅层状态与实测单损入口。以未见科和改写题检验，按接近教学成功率、步长和保护余量复核。停止把相对压低邻株或联合翻转当成身份或乘法门的充分证据。

## 181. P4618　从名段预测交互、跨属性与双向保护 [2026-12-24 08:24]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14129) · [报告](tests/gpt5/result/p4618/README.md) · [逐对预报](tests/gpt5/result/p4618/forecast.csv) · [同株花色与花季](tests/gpt5/result/p4618/domains.csv) · [编辑结果](tests/gpt5/result/p4618/edits.csv) · [首选](tests/gpt5/result/p4618/wins.csv) · [54项清单](tests/gpt5/result/p4618/final.json)。以用户 12-24 指令及 AGENTS 第 17 条更新为准，允许非色知识属性对照。颜色优先，未扩推理。Qwen3-14B 串行 3 批，旧物种换问法，41 种保留，完全离线，客户端未动，本机复算。
- P4617 q4 他科训练，20 科 51 对 q5 学→俗 hs[19] 预测 M 的 RMSE 7.50，零 9.04，区间跨零；满足 T>|M| 两方向真 2、7 对，仅命中 0、3。I₆ 直接预测 hs[19] .005309 较嵌入 .005702 有改善，未稳定胜词形。P4464 目录是花季非月份。62 科 304 株花季 232 对、全猜春 229 对，秋冬各 4 株。同株花色 162 对。共答对 119 株，交互差跨零。
- 四名联合使用人工别名及邻株，B19 等式求解后 T_eff>|M_eff| 51/51，实际双向相对胜出 50/51，首选全保且改色 7/102 单向、0/51 双向；七次均超 .25 漂移。第 75 对误伤叶色，第 79 对新问过而教学问失守，第 85 对改对却损保护。仅载入系数并借源缓存复原，未验收冷启动。
- 继续预测多色边界、共同量及差异量。四名联合 q5 有 41/204 个目标超过旧色却输第三色，须匹配实际教学成功与参数预算，约束目标绝对增量和非目标漂移，检查新问法、未教别名与其他属性。花季补平衡与属内异季材料。

## 182. P4619　十一色边界、物名与叶色保护 [2026-12-24 08:45]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14216) · [结果与复核](tests/gpt5/result/p4619/README.md) · [冻结清单](tests/gpt5/result/p4619/final.json)。Qwen3-14B，20 科旧 51 对，50 对原回答合格。离线，未接中心、未改客户端。edit1 分数已写，摘要失败，由 repair1 复算几何并逐值核回，勿把两者当两批。
- 改问 q6，joint 51 对相对方向全正但严格同色双向 0/51，单向 9/102。全输入正交保护使 q6 损伤 94→1/612，但十一色双名命中 41→0/102。按科留出，hs19 最强第三色 91/204、保护 RMS .688，均不胜条件先验 101、.671。
- 等预算追加，放开目标物名比放开问句后缀多 2.389 [1.864,2.935] 新旧增益，叶色受损 8 vs 1，仍无完整成功。澳洲 342 花季、240 叶序，去属泄漏后 hs19 只在叶序胜词片，叶序无属内对照，花季月序待核。
- 停止扩大硬投影。复用 scores、conditions、预测锁、direction 与 traits，下一阶段同前缀不同问法下比较下游分差灵敏度，以保护答案余量替代保护整段激活。新科、单名教学、相近成功率及跨属性保护分开核验。

## 183. P4620　三属性敏感度、功能保护和扩大复核 [2026-12-24 10:06]
- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14291) · [结果](tests/gpt5/result/p4620/README.md) · [98 项清单](tests/gpt5/result/p4620/final.json)。Qwen3-14B 离线，未改客户端和原盘。有效批 capture1、geometry1、edit2、path2、save2、reload1。edit1 显存停机、path1 旧路径、save1 维度错已修正，失败不计样本。
- B19 物名输入逐值相同。按科花叶同色差 D 余弦 .532、各自首减次 .096。固定三属性更新，改问 q7 物名单独 / 其余单独 / 联合双名改对 2 / 18 / 58 次，共 102 个方向，41 次只联合命中。分差交互却为 −.731，不能把跨阈值当成超加。
- 同一批 58 个方向命中，加叶序保护将 q7 叶序改答 27→20。q5 和 q7 同时保首选并改对 34/102，双向 2/51，中心漂移 ≤.25 下为 0。独立进程读回权重因子，58 对改 A 换问失效，80 对四问局部双向过，但各方向均误及其他植物，完整验收未过。
- 旧 joint 按科预报第三色 hs19 97/204 低于先验 105。下一步优先对照未见对象的有符号分差与下游敏感度，分开优化、校准、验收保护池，控制学习率并单测只教学名的迁移；勿把 58、80 对及 stress.json 反例当新锁箱。

## 184. P4621　下游敏感度与跨物体保护 [2026-12-24 19:24]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14393) · [结果](tests/gpt5/result/p4621/README.md) · [72 项清单](tests/gpt5/result/p4621/final.json)。离线 Qwen3-14B，复用 P4620 的 20 科 51 对。kernel1、trace1、edit1、causal1、verify1 完成，未改原盘与客户端。q10 新问法与 q7 同接收者，均已开封。
- B19 物名十分之一微扰，花色新旧差 +.189。钳回 B20–25 MLP 剩 .105，B26–31 V 剩 .081，联合 .044，叶色叶序也受影响。每对另留 4 科。预报 q7 跨物体固定分差 RMSE 先验 .668、hs8 .651、q5 接收者导数 .480。仅固定两候选漏报 289/461，不用事后双边界充当盲报。
- 只教学名不看俗名，q7 学名 66/102，真俗名 8、错物俗名 10，真减错按科分差 +.201 但命中率差跨零。原双名与扩大保护在本对 q5、q7 双向均 2/51，外测改答 461→118/2448，目标命中 58→37。追加 q10 保本对一阶响应，改答 534→224，目标命中 50→30。两问法分别纳入外测均无双向通过，保护未达同效门。
- 优先复用 match.npz、verify1/q10.npz、kernel1 与 trace1，将换问梯度变化、原解引起的工作点变化和有限步余项拆开。下一批先锁未见来源科与接收科，等学习成效及实际剂量比较全竞争边界。停止只追加单问法约束，跨名结合错配学习与未教新色验证。

## 185. P4622　下游梯度漂移、保护及别名学习 [2026-12-24 22:21]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14437) · [报告](tests/gpt5/result/p4622/README.md) · [88 项清单](tests/gpt5/result/p4622/final.json)。Qwen3-14B 本地离线，八批 GPU 完成，未动原盘、客户端和中心。P4621 的 20 科 51 对继续用于编辑，q11、q12 已开封。q12 用 12 个分离的外测科，41 对白花，非全新物种。
- q10 修正损失原始均值 −.357，换问 −.155、初次编辑引起的敏感度漂移 −.195、非线性余项 −.007。q11 全色相对原前二检出 68→173/233、误报 204→627。q11 学得的 .52 到 q12 原解 RMSE .398→.420，停止通用标量缩放。
- 逐向等范数。q11 双名目标 22→20/102，外部改答 247→223/2448。q12 目标 51→47，外部 271→246/1224。两问降损过预设门但教学代价仍在。q12 两臂均只有 80 对双向过，计 q11 和 .25 漂移都无通过，未达精确编辑。
- 名称换问二选一未学、正确、错配为 132、167、97/204。正确组后续只教学名，主色真俗名 4、错物 2，紫色 43、44，迁移未过。单目标改 A 与改 B 的参数余弦约 .938，主色加保护后 −.742，求解几何不等于自主绑定。复用 bank1、bind1、angle1、casebook.csv。
- 下一轮同色同算法交叉，比较关联前后重算与冻结第二步。以两俗名敏感度差的变化和两学名颜色更新差预报双向选择性 S，单列方向偏置 R，检验 S>|R| 及真实全色行为与保护。先锁未见来源科，不再用配对正确代替颜色继承。

## 186. P4623　跨科交互与梯度重算 [2026-12-24 23:03]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14495) · [报告](tests/gpt5/result/p4623/README.md) · [逐对表](tests/gpt5/result/p4623/pairs.csv) · [66 项清单](tests/gpt5/result/p4623/final.json)。Qwen3-14B 仅离线，六批 CUDA，未动中心、原盘权重和客户端。排除 P4622 原池 32 科，新取 48 科各 1 对，47 白 1 绿，均改蓝。q13、q14 已开封，后续只作发现。35 对基线双名双问正确，16 对还满足正确关联后名称四问都对。
- 名称分歧词片二选一未学、正确、交换为 132、163、102/192。B19 down 的学名原始梯度余弦 .806，前缀与问句贡献 .687。差异分账中学名独有词片与问句各占 35.7%、34.1%。见 reuse1/ledger.npz。保护解余弦变负是投影代数。差放大 λ、和缩小为 1/λ 使 q14 冻结解 S/R 误差 .058/.081→.037/.035，用实测普通解，非事前预测。
- predict1/forecast.npz 先锁，core1、guard1 再实测。保护重算同问 q13 全步 S/R 过零基线，q5→q14 RMSE .189/.119 输给零 .130/.093。S>|R| 预报 22、实得 17、交集 12。冻结改重算实得 13→17，新增 9 丢 5。编号 19 两个方向分差都改善，俗名都没改成蓝。
- 重算时普通与保护的颜色步范数均 .8，两问双名目标 68→10/96，改答 734→213/1536，欠学习，不可宣称同效。8 组及统一加蓝全部双向全过 0/48。按 16 项保护统计用 paired.json。逐项核对 15360 条。未验证重载或自由生成。
- 下一阶段复用现存梯度和响应分离模板与物名贡献。新科新问交叉前缀、距离和共享词片。预注册等量等效比较、十一色最小领先及外物保持，未满足则保留代价曲线。先检验俗名有效敏感度是否随正确关联选择性改变，再做来源替换与救援。停止凭分差或投影反向宣称身份绑定。

## 187. P4624　公共位置敏感度、跨名救援与等效保护 [2026-12-24 23:30]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14569) · [报告](tests/gpt5/result/p4624/README.md) · [70 项清单](tests/gpt5/result/p4624/final.json)。Qwen3-14B 六批 CUDA 本地完成，未动中心、原盘权重或客户端。P4623 的 48 科按 16/32 分开，q15–18 已开封。32 科全部白改蓝，26 科原先四问四名全对。
- 目标为蓝减白对 hs20 的梯度，先在同名类内两株作差。前缀9片、问尾6片的 hs14 封存预报分别胜零差 6.05%、3.88%，优于 hs0、词形及长度。换名直用预测变为 −4.39%、−2.55%。两名类差方向余弦仅 .094、.081。保留 capture1/inputs.npy、forecast.npz、probe1/probe.npz。
- hs20 提问末6片成对取中点，前缀梯度差相对 RMS 变化 .466。原差可复原，真异名全幅恢复 −46.2%，q18 追加四分之一幅 +3.13% 仍未胜中点及随机。不可把前缀敏感度解释为前缀前向得知物名。
- 普通、预设 .25、补充 .08 两问双名学成 48/44/45（共64方向），保护改答 557/551/557（共1024项）。.25 学习差超5点，.08 更新量差 .0101%、学习差 −4.69 点，救回1项新增1项，均无双向过关。统一调分也无通过。复用 scores.json、alias.json、dose.json、outcome.json、light.json。
- 停止沿原投影只调强度。下一阶段以跨名共享差异为预测目标，在新材料匹配词形、位置和同色错物，分离物名到提问的注意力选择、内容及 MLP 对下游导数的影响。先封存有符号干预及全色预报，再消融救援。

## 188. P4625　跨名与六层分支 [2026-12-25 00:01]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14627) · [报告](tests/gpt5/result/p4625/README.md) · [63 项清单](tests/gpt5/result/p4625/final.json)。Qwen3-14B FP32，离线四批成功，两个初始化问题已修复，未改中心、客户端和原盘。旧 47 科 q15 训练，逐科剔除同科训练项。P4623/24 配对外 20 科 43 对 86 株，q19 已开封，全部白花，四名原答全对 34 对。两类均等长 13 对。
- B8–13 提问末6片天然写入差，MLP 沿本层变化投影约 74–91%，B13 沿六层净变化 .408。消去选择/内容引起前缀敏感度物间差相对 RMS 改变 11.2/16.9%，问尾 14.9/21.8%，不可当等能量比较。Gate 与 Up 对 MLP 联合效应不加，余项约 63%。整体注意力与 MLP 消融影响接近。
- hs14 同名预报前缀 D 增益 9.14%，跨名训练 −5.46%，问尾跨名 −7.94%。真异名四分之一幅救援 −2.10/−2.51%，未胜全部对照。原差回填复原。联消后沿原物间差方向保留 .932/.898。只消 MLP 的十一色跨名余弦下降 .030 仅为探索。
- 复用 route2/arms.npy、test1/d.npy、forecast.npz、summary.json、cases.csv，见协议与报告。下一步对 hs14 原状态与联消态交叉控制 B14 以后的物名再读和提问状态继承，增加 hs8 入口差对照。用留出预测区分早期继承、名字未受扰及后续重新形成。停做全差调幅和按写入排名猜因果。

## 189. P4626　语义场图谱复核与跨属性来源竞争设计 [2026-12-25 01:08]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14722) · [证据边界与下一阶段方案](tests/gpt5/result/p4626/README.md)。仅复核与设计，无新模型结果。P4599 的 93.02% 保留真实共同量，自由预测共同量为 81.28%。P4154 时态早层整态多列 .841 与末列 .085 提醒干预对象会改变层位判断。P4619 叶序 +19.6 点为探索性探针。
- 先复用 P4620、P4625。先名后问时同前缀名位跨属性前向差必须为零。花色与叶色固定色词，交叉物名、属性提示前后置与改写，分列物名及问尾交互增量、敏感度、原生分数。叶序合格后作迁移，花季作先验对照。
- 下一轮分开控制 hs8 提问差、B8–13 新增差与 B14 后再读物名差，做八格及名后分隔位对照。区分受控与释放后求导。封存跨科跨问预测，要求双向异名胜错物。停做按激活量给身份下结论，不能把不同任务不同干预的读数拼作固定层序。

## 190. P4627　三属性语序与八格因果图谱 [2026-12-25 01:57]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14741) · [本地交互图谱](tests/gpt5/result/p4627/atlas.html) · [报告](tests/gpt5/result/p4627/README.md) · [100 项清单](tests/gpt5/result/p4627/final.json)。Qwen3-14B FP32，7 批成功，test1 显存保护后 test2 成功。跳过中心，不改客户端。226 株 3672 条自然提示，开发 192，正式 3480。测试来自旧目录。双名 14 科训练，24 科换问验收。另有 22 科异花色和 20 属异叶序八格。
- 提示后置所有层名位跨属性差 0。前置花叶新增交互未胜框架改写。补充只换一词片胜同部位近义改写 +5.39，仍有词频与搭配混杂。问尾末六片 E 继承、W 六层新增差、R 后续直接读名差。三关后仅恢复 R，物间差均方降错 97.01/96.77/92.09%，不能当事实正确率。覆盖名后八片三关为零属构造核验。W×R 损伤调制未过。hs14 同名预测 +7.16%，跨名 −.40% 跨零，真异名救援失败。
- 目录异花色正确配对优势 +24.4 点，关 R 后 0。只留同属花色或剔除带明显叶序提示词的名称，两路损伤差均跨零。先复用 atlas1、test2、label1、grad1、matched1 和 robust.json。停止将相同通路直接认作跨名称身份。下一阶段补同属无提示异值对，固定后段提问状态，交叉物名 K、V 与 B8–13 名段交互去除和恢复，封存新科新模板预报并核对同色错物。

## 191. P4631　完整物名写入与后层 K、V 分开测试 [2026-12-25 02:24]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14852) · [本地报告](tests/gpt5/result/p4631/README.md) · [逐项统计](tests/gpt5/result/p4631/results.json) · [复算](tests/gpt5/result/p4631/audit.json) · [51 项清单](tests/gpt5/result/p4631/final.json)。Qwen3-14B FP32，P4627 旧框架 912 题拟合，换框架 1340 题验收，936 题补救援。early1、fit2、test1、rescue1 成功。fit1 断言失败保留，追加固定自然均值对照后重算。离线、未动客户端。
- B8–13 整段物名新增差 N 与 B14–39 对名后八位的重读 K、V 八格。两路都用各自均值仍有原始分数漂移 1.978，花色该变化能量的 99.85% 是两物共同移动，固定同一均值误差 <0.000033。停止把取各自均值当成完全相同的背景。异花色 93 对中 67/69 科关 V 比关 K 更改变物间差，目录正确分配 S 及两项主干预指标均跨零。异叶序 15 属，单叶复叶 26 属，更严去词形后没有稳健的个体事实优势。
- 双名 33 科，花色原名半差恢复学名/俗名 90.8/93.3%，单补 V 72.9/90.4%，单补 K 15.9/23.4%，真异名均负且未稳定胜错物。hs14 预报花色读取概率差的干预变化同名 +11.17%，跨名 −5.98%，跨名蓝白竞争 −5.33% 跨零。先复用 early1、test1、forecast 和 rescue1。下轮分离事实资格与验收问法，固定共同量再测试曲率和功能对齐，保持同属同色错物对照，停止以直接异名半差搬运作为身份判据。

## 192. P4632　双向耦合、路径曲率与事实资格 [2026-12-25 03:04]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14896) · [本地报告](tests/gpt5/result/p4632/README.md) · [四问异色对](tests/gpt5/result/p4632/stable-flower.csv) · [路径比较](tests/gpt5/result/p4632/compare.json) · [73 项清单](tests/gpt5/result/p4632/final.json)。单机 Qwen3-14B FP32，七阶段通过技术校验，离线跳过中心，不改客户端。先复用 screen1、freeze、confirm1、jet1、tail1、function1、path1、repeat1。
- 2133 个花色学名，初筛 61 对，四问均对 11 对仅 4 属，4 对含 citrin，预选第一对复现 3/11 属。两物均有 strong 标志仅 Achillea filipendulina 与 A. clavennae。双名异色初筛 0/3366。同色双名第五问 26 属真配优势 +0.00139 跨零，停止直接认身份。
- P4631 异花色 33 科物名 B8–13，每块后钳制共同量再于 hs14 回填自然共同量，物间差末端损伤 RMS 0.1613。全幅单中心二阶预测失败。后续探索每侧 4 点积分使共同漂移与半差误差较零下降 82.15%、99.95%，末端较单中心一阶降均方 97.45%。固定算法迁移同色、叶序、叶型仍改善。乘法交叉和 RMS 对近似最重要。此为真实 hs8 输入、真实原层算子、固定提问接续的高成本数值积分，非独立盲测或事实准确率。下轮扩双名异色事实资格，换独立科和问法，压缩导数计算并检验 Gate×Up、RMS 交互的原模型作用。

## 193. P4633　路径压缩、联合因果与蓍草救援 [2026-12-25 03:32]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14947) · [本地报告](tests/gpt5/result/p4633/README.md) · [路径与联合汇总](tests/gpt5/result/p4633/summary.json) · [蓍草](tests/gpt5/result/p4633/ach.json) · [跨名](tests/gpt5/result/p4633/identity.json) · [60 项清单](tests/gpt5/result/p4633/final.json)。Qwen3-14B，离线六阶段技术通过，跳过中心，未改客户端。复用 path1、tail1、joint1、ach1、transfer1、names1。保留 P4632 四点积分作曲率分账。
- 异色 33 科，原 hs8 和真实后缀接续，三点一阶积分对四点曲率法末端均方降错 87.2%，29 科改善。近端切线 RMS 0.00807，三点 0.02642，B8–13 分段计时三点 6.19 秒、原生 0.88 秒，未获加速。Gate×Up 与 RMS 去共同偶项的物间差交互 RMS 0.1586，错向 0.0589，32/33 科更大。叶序未稳定。操作依赖配对与对齐，不能把响应当作独立参数地址。
- 蓍草主例六问，双对 5→整名去写 0→整段恢复 5，跨问同物 3，交换黄白 0，白花改为同色错物仍 5。127 同色属与 162 异色属跨名功能优势皆跨零。补21 异名四问仍无合格双名异值对。下一步先检验换同色参照仍稳定的成分及多个等幅方向，扩大独立双名异色资格库，封存未知干预的有符号预报。停止用原样回填宣称身份，停止单纯加节点。

## 194. P4634　固定黄花蓍草更换参照、联合预报与跨名检验 [2026-12-25 03:52]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L14989) · [本地报告](tests/gpt5/result/p4634/README.md) · [主结果](tests/gpt5/result/p4634/summary.json) · [对齐复核](tests/gpt5/result/p4634/audit.json) · [位移接续](tests/gpt5/result/p4634/transfer1/summary.json) · [合格双名](tests/gpt5/result/p4634/binding1/summary.json) · [65项清单](tests/gpt5/result/p4634/final.json)。Qwen3-14B 本地六阶段完成，跳过中心，未动客户端。先复用 early1/hs8、hs14，fit1、test1/gr，pred.npz、statepred.npz、readout.npz 及 ctrl1、binding1。
- 参照只用于构造干预。固定 A. filipendulina 学名六问全黄，俗名0/6。验收28科138个参照，联合去共同项 ΔGR 按科 −0.783，I +0.437，改对齐62次反号，换问23次反号。验收等长47属同参照跨问目标位移比同属换参照余弦高0.212，全47属同向。合计69个等长属黄白参照的差跨零，合格异色不足。学名俗名同色对照127属未过，追加四问合格159对换问156对全对，双向功能优势仍跨零。不要用重复词形、只覆盖属名的左对齐或答对率判定身份绑定。
- 封存局部预报对训练均值降错 −5.12%，方向96/138 对101/138。探索中 hs14 位移比训练均值降错10.85%，原后层读出比训练分差变化均值多错43.15%。下轮优先分解真实与预报位移之差在后层敏感方向的投影、路径曲率与第三色竞争。冻结训练侧方向后才验新目标，补双名异色及对齐匹配。停止单纯降低状态均方和单目标换问扩量。

## 195. P4635　敏感度分解、多目标预报与跨名功能 [2026-12-25 04:23]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15031) · [报告](tests/gpt5/result/p4635/README.md) · [预报与分解](tests/gpt5/result/p4635/summary.json) · [K/V](tests/gpt5/result/p4635/routes1/summary.json) · [错物匹配](tests/gpt5/result/p4635/specific1/summary.json) · [跨名](tests/gpt5/result/p4635/identity.json) · [79项清单](tests/gpt5/result/p4635/final.json)。Qwen3-14B，本地八阶段完成，跳过中心，未动客户端。复用 early1、grad1/2、fit1、test1、ghat、forecast、decomp 与 verify。
- 蓍草旧138参照，已知误差的路径积分诊断过门。374种484名中留出30科191种252名，梯度×递推对直接累加降错26.91%，对训练均值12.49%区间跨零，校准版13.37%待复核。混合核自然首选全白，54次首选变化检出0次。159对跨名功能优势跨零。三项主判仅旧诊断过门。
- 去真实梯度投影只占位移能量0.0249%，黄白分差变化 RMS 0.810 对等幅错向0.017。B14–39 只换V复现GR分差比零预测降错96.01%，K为7.46%，非贡献率。匹配错物后真实方向优势0.128，预测方向0.0166，后者定向与幅度仍用真值。下一阶段多色平衡、训练侧敏感残差与V写入联合预报，独立校准、第三色切换、同色保护与跨名错物对照。停止将同名复现和已知误差诊断当成身份识别或提前预报。

## 196. P4636　十一色边界、敏感度来源与双向保护 [2026-12-25 04:47]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15086) · [报告](tests/gpt5/result/p4636/README.md) · [预报](tests/gpt5/result/p4636/summary.json) · [因果](tests/gpt5/result/p4636/mechanism.json) · [等幅对照](tests/gpt5/result/p4636/control1/audit.json) · [跨名](tests/gpt5/result/p4636/identity.json) · [保护](tests/gpt5/result/p4636/guard.json) · [107项清单](tests/gpt5/result/p4636/final.json)。Qwen3-14B 离线，未动基座和客户端。复用 early1、fit1、test1、causal1、split2、control1、edit1、reload1、dose1、small1。split1 汇总导入失败，已修复重跑。
- 留出 54 科 457 种 518 名，三主判仅 hs14 预测 B28 逐片 V 过门，较训练均值降错 7.90%。55 色差主预测降错 16.60% 区间跨零，实测 45 次换色检出 0，给真起始分数后新赢家命中 24。新增组名录命中仅 26/266。256 对梯度差按内积分解选择/下游约 72/28，预报误差的梯度项约 70%。本人预测方向等幅胜等长错物，159 对同属同色跨名优势跨零。
- 合格 15 对严格双向 0。保护版 30 方向原问学名成功 12，双名双问成功 1，控制全保 12，无同时成功。起点零梯度约束随剂量失效。下一轮独立材料联合预报初始排序和变化，分开预报 P、D、逐片 V，匹配同属同色词形，沿途重算梯度并预报首次越界。在预算和教学成功率均可比前暂停旧面板调参。

## 197. P4637　十一色初始竞争、P/D/V 分项预测与动态保护 [2026-12-25 05:07]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15132) · [报告](tests/gpt5/result/p4637/README.md) · [分项](tests/gpt5/result/p4637/score1/summary.json) · [八格误差](tests/gpt5/result/p4637/factor1/summary.json) · [跨名](tests/gpt5/result/p4637/alias1/summary.json) · [双向](tests/gpt5/result/p4637/guard.json) · [三问复核](tests/gpt5/result/p4637/transfer1/audit.json) · [96项清单](tests/gpt5/result/p4637/final.json)。Qwen3-14B 离线串行，未动客户端和基座。复用 early1、fit1/test1 的 P/D/V、权重与 lock、alias1、dynamic1、reload1、transfer1、factor1。
- 63 科 660 种 739 留出名。三主判仅初始 55 差胜均值和词形，旧物名核仍更好。hs14 合成干预胜均值 21.34%，比直接回归降错 10.06% 区间跨零。69 次真实换色命中有变化 7，误报 43，两个赢家全对 0。P 单换真值反使均方升 25.10%，D/V 均真后换 P 才大幅降错。159 对同属同色正确俗名优势 0.39% 跨零，严格配平仅 1 科。
- 两问合格 12 对，动态原步学名原题 24/24，俗名 0/24，严格双向 0/12。同范数同教学成功子集未见损伤减少。葱属学名宽判两问双向成功，三种新增问法仅 1/6，五问宽判失败。停做旧面板剂量优化。下一轮以两端首选和误报为主，预测条件联合变化、跨问法敏感度及保护失效，补多科严格错物匹配，区分已见模板和未见模板。

## 198. P4638　P、D、V 联合预报与跨问保护 [2026-12-25 05:45]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15187) · [报告](tests/gpt5/result/p4638/README.md) · [封存](tests/gpt5/result/p4638/lock.json) · [预报](tests/gpt5/result/p4638/score1/summary.json) · [梯度](tests/gpt5/result/p4638/grad1/summary.json) · [保护](tests/gpt5/result/p4638/guard.json) · [审计](tests/gpt5/result/p4638/audit.json) · [96 项清单](tests/gpt5/result/p4638/final.json)。离线 Qwen3-14B，未动客户端和基座。复用 early1、fit1/test1、pred2、score1、grad1、update1、reload1 以及 anchor、transfer、guard、audit。pred1 与 stopped 仅故障记录。按层释放缓存和宽度初始化见 p4638_run.py。
- 63 科 787 种 866 名留出。校准二阶比 hs14 直接回归降错 31.14%，比校准乘积升错 0.44% 跨零。只换真 P 升错 23.46%。91 次实际翻转，联合完整命中 0，误报 12%。给真实起点命中 30，给真实变化仅 7。同名 A/B 739 名两问同一换色 26 次。勿混用历史答案与纯输入预报。
- 同学名跨问梯度余弦 0.941，正确俗名胜错物 +0.00564 跨零。五问合格 10 科 11 对，动态学名双问 19/22、五问 2/22，未教俗名双问 0，严格双向 0/11。明教两名五问成功 4 个方向均有误伤。半步线性预报受约束邻株损伤 0，实际 8 题。停止旧池调剂量和加邻域高阶矩，下一阶段留新科新模板联合预测同名起点、问法交互与路径积分余量，按两端正确及误报≤5%验收，补多科匹配错物对，验证首次越界、同教学率同预算与双向重载。

## 199. P4639　同物多名称多问法、初始竞争与梯度漂移 [2026-12-25 06:05]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15227) · [报告](tests/gpt5/result/p4639/README.md) · [矩阵评分](tests/gpt5/result/p4639/summary.json) · [去重配对](tests/gpt5/result/p4639/challenge.json) · [交互删项](tests/gpt5/result/p4639/boundary.json) · [漂移](tests/gpt5/result/p4639/drift.json) · [重载](tests/gpt5/result/p4639/guard.json) · [71 项清单](tests/gpt5/result/p4639/final.json)。离线单卡 Qwen3-14B，无中心归档、基座和客户端变更。复用 matrix.npy、early1、pred 和 components、probe1、step1–3、reload1、两份 lock。重算走 p4639_audit.py，干净新运行走 prepare.py。
- 1,122 种双名两问，训练 26 科，留出 57 科 720 种。未见 D 问联合初始和增量均方比 hs14 名段核高 17.05% 和 14.52%，真实换色完整命中 0/122。名称×问法交互仅占起点能量 0.34%，事后同时扣起点与变化交互会漏 45 次。106 对同属同色词形成本持平，hs14 正确配对优势 +0.00548，相对嵌入提升跨零。去重复 41 对仍有 29 对偏好正确，四格掌握且匹配仅 2 科。
- 五问和七问合格均 11 对，1/4 步后外推终点梯度降错 23.70%，二阶预测首次越界 5/6、固定梯度 4/6，旧终点已知。双工作点教学成功 11/22、学名七问 0、严格双向 0/11。改 V. collinsii 选 75% 时学名七问全蓝，俗名仍黄，邻物原题保持、留出误伤。停止旧剂量搜索。下一轮同义与指代交叉，验证新修改方向的越界预报和未参与求解问法的保护，扩充真正掌握的多科配平材料，再检验跨名功能残差。

## 200. P4640　RDC 当前证据边界与下一阶段判别计划 [2026-12-25 06:09]

- [理论复核](research/gpt5/docs/AGI_GPT5_MEMO.md#L15266) · [双线候选 P4630](research/glm5/docs/AGI_GLM5_MEMO.md#L44269) · [最新实测 P4639](#L2105)。仅整理既有证据，不计新实验或复现。保留条件化状态、选择与内容写入、竞争分差、参数变化四者的联系，未证明唯一状态、百万容量或跨能力统一。勿将输出删项当内部消融。
- 下阶段先补确实掌握的双名异值例外与同色保护，分开同义改写和属性指代。固定可见输入及预算，检验同一压缩状态能否预测多种后续问题和干预，主动找近状态却异响应的反例。保持初始与增量分账、双端命中和误报门。新方向先锁首次越界与受害对象再改，独立双向重载，拒绝另计。沿用 §199 停做条件。

## 201. P4641　跨名功能状态、B28 对向干预和改橙保护 [2026-12-25 06:33]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15300) · [报告](tests/gpt5/result/p4641/README.md) · [80 项清单](tests/gpt5/result/p4641/final.json) · [核预测](tests/gpt5/result/p4641/summary.json) · [对向预报](tests/gpt5/result/p4641/exscore.json) · [名称方向](tests/gpt5/result/p4641/signscore.json) · [双向重载](tests/gpt5/result/p4641/guard.json) · [梯度路径](tests/gpt5/result/p4641/integral.json)。复用 P4639 旧材料，本机离线单卡 Qwen3-14B，未改客户端、基座或规则。复核 p4641_audit.py。保留 states、forecast、hold1、opposite1、probe1、step1–3、reload1 和各封存记录。
- 57 科 D 问 1440 题。256 维过平均压缩门但三组翻色双端全零。新动作末片/其余名片 V 反向增减，同题实测起点和分片斜率预报中 117/122、88/100，未过两向 90% 门。只给 hs20 各中 1。同名 C/D 分片响应余弦 .892，学名/俗名 D 为 −.388，末片角色混杂。41 对去重中真别名优势跨零，双名双问掌握仅 7 对 2 科。
- 改橙时起点邻物斜率近零，终点 2.669。二阶抓住 15/15 受损题但误报 23，实际梯度积分只作事后核对。两处约束与重算共同教成 12 方向时损伤 18 对 80，所有方案严格双向 0/11。停止旧池加秩与剂量搜索。下一阶段补新科，交叉语义角色、名片位置与等幅随机分组，分开同义和属性指代，区分纯输入、自然起点和干预校准，先报竞争者入围和沿程漂移边界再验证。

## 202. P4642　双模型跨名反向、竞争边界与梯度漂移 [2026-12-25 07:10]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15334) · [报告](tests/gpt5/result/p4642/README.md) · [实例](tests/gpt5/result/p4642/name-routing.html) · [复核清单](tests/gpt5/result/p4642/final.json)。按 AGENTS §7.1 限本地 Qwen3-14B、GLM-4-9B-Chat-HF 串行。旧面板新动作，离线，未动客户端与基座。
- 留出 53 科 674 种，B28 末片对向放缩导致双名十一色变化反向 Qwen 583 种，双长度匹配 47/49，首片仅 45 种。双词块交换后追随原片优于固定末位，名称角色与词形尚未解耦。GLM B28 反向 204，训练科选 B26 后 476（补测）。同属同色个体差异未证实跨名对齐。
- 完整末词翻色起止同时命中 Qwen B28 联合 0/121、GLM B26 联合 1/36。给真实起点和末片响应后随机动作可校准，不能称输入预报。B28 漂移按 Δg·Δx 逐段相减，两模型各 260 行抵消 75/85%。Qwen 改橙 88 保护题次重放，初始近零斜率到终点绝对均值 2.436，乘积和末端 RMS 需同时跟踪。
- 下一步双模型同规选层，去名称类型标签、配平词形和位置，在新科自然问法预报逐片有符号贡献及初始分差，做同属错物与真别名阻断和救援。保护线预报沿途抵消与首次越界，未过双向门前不宣称精确编辑。

## 203. P4643　双模型逐片有符号贡献、跨名救援与梯度抵消 [2026-12-25 08:16]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15374) · [报告](tests/gpt5/result/p4643/README.md) · [复核清单](tests/gpt5/result/p4643/final.json)。AGENTS §7.1 不变，Qwen3-14B 后 GLM-4-9B 串行，离线未改客户端。更正旧对话表，P4642 GLM B28 首片反向 210/674，B26 为 115/674。
- 26 训练科同规选择 B28/B26，逐科留一稳定。旧题新动作，53 科 674 种 1,348 行。去名称类别标签 hs[14] 最强片命中 1214/941 行，单片消融翻色仅报对 2/194、3/36。给实测起点与逐片贡献后合成旧整末词干预可中 112/121、34/36，不能当提前预报。双名合格同色真供体恢复优势 −.85/−9.52 点。154/312 与 80/180 个供体对前缀完全相同，控制后仍无稳定身份优势。
- 学名最强片早于种加词 665/674、410/674。同属等长初始分差经留一科缩放后误差降 12.6/18.3%（事后校准），属名片效应差仍未过门。乘积贡献逐单元按两端梯度和乘门差与 Up 差核对。临时 V 扰动半程漂移外推有效，Qwen 改橙 88 保护题次同法 RMS 从 4.98 增至 9.78。
- 停止把最强位置等同可编辑身份。下一步固定相同属名前缀、配平模板与长度，在双名确知异色对交叉操纵种加词 K/V 与提问 Q，检验新科分差及作用差的独立预测。另按步长与分差配平检验门乘积重排对首次越界的预警。

## 204. P4644　GPT5 研究路线同行综述 [2026-12-25 08:22]

- [综述正文](research/gpt5/docs/AGI_GPT5_MEMO.md#L15430)汇总历史沿革、RDC、九块机制拼图及公式，现役证据截至 P4643。链接可回到原 Phase、冻结产物和图谱，选定核心文件与清单哈希一致。本条仅资料复核，零 GPU，无新实验、复评分、中心操作或发布；长期规则和优先级依 AGENTS。
- 实验恢复入口仍在 §203。两项目标均未过门。优先补确知的双名同属异色与同色保护材料，在新科新问法同时预测起点、逐片有符号贡献和赢家变化，再用新更新方向检验首次误伤与双向重载。阶段性扩大同时存取和编辑规模，须以这两项验收的可审计证据为前提。
- 2026-12-25 09:19 [P4646 综述补正](research/gpt5/docs/AGI_GPT5_MEMO.md#L15591)明确上述各项已有大量实测：P4525/P4534 已筛双名同属异色，P4520/P4588/P4595 已测前缀与读取来源，P4637–4643 已做冻结预报，P4602–4641 已多轮双向重载和预测误伤。复用已有未通过判决，等价设计不重跑。P4645 的新组合对照见其协议与后续执行记录。P4646 为文献台账复核，无新增实验。

## 205. P4645　固定属名前缀的种加词 K/V 与提问 Q 交叉干预 [2026-12-25 09:38]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15615) · [报告](tests/gpt5/result/p4645/README.md) · [清单](tests/gpt5/result/p4645/final.json) · [技术核查](tests/gpt5/result/p4645/audit.json) · [逐边复算](tests/gpt5/result/p4645/validate.json)。承接 §204、P4646 的综述与去重提醒。AGENTS §7.1 复核不变，离线 Qwen3-14B B28 后 GLM-4-9B B26，未更新客户端。
- P4632 旧面板上新动作，留出 47 科 986 对双向。八格联合换种加词 K/V、提问 Q 后向供体靠近 22.86%/22.78%。K/V 交互均方的 97.15%/98.55% 在双向交换时同向。实测单换之和取双向半差重建三换降误差 96.82%/97.99%。追加探索，32 科 152 个环逐对遮边，依其余实测双向差补回 KVQ 半差降误差 98.52%/99.00%，只换 K 仅 41.68%/−14.49%。一组一个环，未证明全矩阵可加或语义身份。
- hs[0]/[8]/[14] 等冻结方法同时命中翻转前后赢家均为 0/49、0/18。491 对异色中学名全对 5/0，双名全对均 0。58 组三元对照中真实减等幅随机的同异色交互均跨零，合格三元组均 0。停止用高抵消比例或闭环复算代表语义特异性。复用 113 对双模型学名同色合格对，只作保护候选。
- 下一步在现有同属等长组预测未测弦和新问题，增加独立短环与错配、等幅随机对照。并列检验无实测邻边的新科节点相对值、共同起点及十个竞争分差。先查 P4525/P4534 行为资格，若随机同样闭合则降级为共享平滑响应。两项最终验收未过。

## 206. P4647　颜色问题去重与下一阶段判决 [2026-12-25 09:40]

- [正文与全量主索引](research/gpt5/docs/AGI_GPT5_MEMO.md#L15690)将 P4428–4643 的 210 条记录归入 12 个问题，标记共享材料链和负结果；每条编号仅计一次。另核 P4645 已完成的双模型运行和选定清单。零 GPU，无新实验、复评分或中心操作。
- 用户当前要求暂停重复颜色测试。保留名内读取、后层重读及门控局部因果。停止把静态单元、真供体搬运、同池加秩或调剂量当成个体地址的重复检验。P4645 联合动作有环内近似可加性，早层完全前瞻仍未过，严格异色双名资格为零；固定层和动作的相对差规律不升级为自然身份。
- 下一阶段直接复用 P4525/P4534 的行为资格、P4595/P4645 的原生交换、P4639/P4641 的保护轨迹。用同预算分开检验共同起点、个体残差、接收者与问法依赖，保留真起点和实测边的条件复算，用独立路径与整节点留出来区分对象相对值和局部平滑。先冻结基准及停做条件；本轮不重启现有颜色队列。

## 207. P4648　未测配对、多闭环和物种功能状态前瞻 [2026-12-25 12:09]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15769) · [报告](tests/gpt5/result/p4648/README.md) · [图](tests/gpt5/result/p4648/unseen-pairs.png) · [复核](tests/gpt5/result/p4648/audit.json) · [清单](tests/gpt5/result/p4648/final.json)。按 AGENTS §7.1 串行 Qwen3-14B B28 后 GLM-4-9B B26，离线，未改客户端。
- 原 25 科训练与 27 科确认分开。94 组 711 种、617 条树边、1,150 条未测配对，先封存后运行新边。原问新边半差降误差 98.94%/98.96%，两条不共边路径的第二条 98.58%/98.57%。356 个全新三角形的净和能量 .193%/.250%。错配 K 为 69.49%/59.59%，组内共享符号对照 47.26%/−36.51%。支持自然同供体计算的可加性。
- 原问 z 迁移新问降至 74.17%/54.96%，以新问树边估计恢复 98.87%/98.77%。从 hs[14] 提前预测半差，原问 +1.35%/−5.38%，新问 +3.50%/+15.06%。赢家翻转联合前瞻，原问 0/36、0/13，新问 0/70、11/129。542 对异色中两问均合格 4/0，双名合格 0/0。功能坐标和语义身份不得合并记账。
- 下一判决分开检验共享对象分量与问法调制，在科和问法均留出的材料上预测 z、十竞争分差及误报。继续对比真起点、真效应与已测路径条件重建。复用 P4525/P4534 及资格记录，异色跨名未达覆盖时停止语义结论。两项颜色验收仍未过。

## 208. P4649　语义场路线评估与跨情境选择检验 [2026-12-25 18:52]

- [路线讨论](research/gpt5/docs/AGI_GPT5_MEMO.md#L15832)，仅核对旧证据，无新实验、中心操作或客户端修改。P4648 的 z 是问法和干预条件下的相对响应坐标。即使只含词形，近似共同的线性响应也能闭环。给真实干预效应而预报自然起点，原问两模型各仅判中一次翻转。不能把精确补边当成语义寻址。
- 优先复用 [P4627](#L2051)、P4620 和 P4648 资格记录，形成同物换属性、同义换表达、双物换指向与位置、同答案错物的交叉材料。按独立问法校准事实与异名资格，正例不足先换材料。按 §7.1 双模型分别验证。用词形位置、固定分工、共享状态加后层读出和条件选择的预测分歧选题。在未见家族与问法上先报自然分差、有向干预、翻转和保护，再交叉分离选择、内容和下游并做双向消融救援。
- 同问补边作为对照。若候选预测不可区分，先重设计材料，暂停局部精度优化。保持颜色优先与可比属性对照。语义路由、百万容量、持久精确修改均待证。

## 209. P4650　输入嵌入与共享浅层如何共同学习 [2026-12-25 20:04]

- [详细方案](research/gpt5/docs/AGI_GPT5_MEMO.md#L15855)。路线讨论，查公开论文并核对旧证据，无新模型实验、中心操作或客户端更新。调整 P4649 优先级，先解学习信号如何塑造嵌入与共享参数，再用条件图谱验收。晚层保留上下文依赖的接收者假说。
- 复用 P4543、P4561、P4585、P4600、P4627、P4648。先依 §7.1 双模型分别校准同词片异情境、同义异词片、异部位和同色错物。核验 B0 对输入行的残差、Q、K、V 回传加和。保持首次前向一致，改变流向输入行的选择或内容梯度，在可恢复副本比较仅学嵌入、仅学浅层、联合学习及交叉装配，分开检验更新预算、教学成功与未教问法保护。
- 前向另做选择、内容、下游接收者的因果分离。若优势仅沿词片共享传播，停止语义升级。若冻结嵌入同样有效，调整其必要性判断。真实梯度不作提前预测输入，受控再学习不能回推原始预训练史。当前不扩大到多步推理。

## 210. P4651　首层输入梯度、共同学习和参数更新来源 [2026-12-25 20:54]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15888) · [报告](tests/gpt5/result/p4651/README.md) · [23 臂与来源对照](tests/gpt5/result/p4651/tables.md) · [图](tests/gpt5/result/p4651/source.png) · [回执](tests/gpt5/result/p4651/execution.json) · [清单](tests/gpt5/result/p4651/final.json)。P4609 原 32 科双方向、P4610 原 25 条部位事实。按 §7.1 两轮串行 Qwen3-14B、GLM-4-9B，累计 1861 秒。离线本地复算，未改原始模型和客户端。
- 首步花色梯度沿总方向的残差/Q/K/V 投影分别为 15/21/12/52% 与 71/3/2/23%。形同的物名前缀可收到不同的梯度。原问两步联合命中 28/64 与 64/64（GLM 原有 7 个），错物学名改变 30/64 与 56/64。等范数联合与独学重组在各模型的原问命中均相同。真减错俗名优势跨零，双向资格仅 32 对和 1 对，均未通过。首步真实梯度预报错物在 GLM 大步严重高估，停用未经校准的有限步外推。
- 补充因果控制只保留属名或种加词的首步参数更新，E、W 分项范数配平。种加词的目标减错物分差优势多 .288/.539，剔除共用词片的 5 科仍为 .293/.550。Qwen 仅种加词原问 0 命中。不能升级为跨名身份或低干扰编辑。先复用 q1/g1 的 grad、steps、scores 和 q2/g2 的 control，下一阶段分开词形与身份、E 与 W，做无词片重叠异名和共享无关前缀、等教学强度双向保护，未达资格不作语义推论。

## 211. P4652　词形、跨名身份与差异方向学习 [2026-12-25 22:53]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15925) · [报告](tests/gpt5/result/p4652/README.md) · [逐物种查看](tests/gpt5/result/p4652/atlas.html) · [图](tests/gpt5/result/p4652/gradient.png) · [复算](tests/gpt5/result/p4652/tables.md) · [执行](tests/gpt5/result/p4652/execution.json) · [清单](tests/gpt5/result/p4652/final.json)。两轮均按 §7.1 串行。旧 32 科 64 方向，另复算 25 条部位事实。离线，原始权重和客户端未改。
- 复用 P4651 原问、改写、叶色及两步更新。俗名梯度必须改用本轮 q1/g1 的 atlas.npz 自身物名行。首层 W 对学名与真俗名的余弦 .183/.512 中，非物名位置之间贡献 .180/.489。去公共题干撞词后 59 方向，真错俗名梯度差跨零。种加词来源更新在异科同目录色对照 55 方向的额外偏移 +.205/+.164，单装 E 或 W 均可产生。不要把词形传播升格为语义绑定。
- 两步 E、W 分块增强 C 或 D，等剂量、都教成且领先接近的 46/56 个方向，另一株绝对分差偏移降低 .301/.279，改答 31→31 / 35→18。参考株原问参与构造，另一株改写改答 22→22 / 9→6，严格双向代理 0/32 和 0/1。复用 q2/g2 的 cal 与 eval，角色 9 为另一株改写，首轮该列为同前缀换问尾。
- 后续以新科、双模型原本跨名答对的材料为先，留出第三种名称和第三株未参与构造的同色近邻。预报全竞争色的首个越界，比较原方向与差异增强，按教成、改写、跨名和保护同时验收。停用裸梯度相似度认人及单点切线大步外推。规则未变。

## 212. P4653　双模型多名称、动态反传和同色双向保护 [2026-12-25 23:39]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15951) · [报告](tests/gpt5/result/p4653/README.md) · [43 条共同资格](tests/gpt5/result/p4653/qualified.csv) · [逐题查看](tests/gpt5/result/p4653/viewer.html) · [表](tests/gpt5/result/p4653/tables.md) · [交集](tests/gpt5/result/p4653/funnel.json) · [方法](tests/gpt5/result/p4653/method.md) · [执行](tests/gpt5/result/p4653/execution.json) · [清单](tests/gpt5/result/p4653/final.json)。离线 Qwen3-14B 后 GLM-4-9B 串行，原始权重与客户端未改。AGENTS §7.1 和范围未变。
- 139 典型色对象，三语名称两条英文问法。共同通过 51，三名无词元重合 43，42 有同色对照。两模型 hs8 同色内匹配均 83/84。全 122 不按答对筛选检索 .898/.840。梯度前后余弦 .354/.102，转向大部落在下游反传 D 项。90 校准、38 留出方向封存，hs8 预报 V 方向变化 .110/.096 低于均值 .142/.137，英文首次越界档与赢家同中 2/38、8/38。
- 严格 14 对共 10 块。英文首问教成 3/28、20/28，其中英文改写也成 0、2，再保两物十二问 0、1。三名六问严格双向均 0/14。中文正确对齐比错误的净蓝分优势 +.762/−.047。Qwen 辅助臂菠菜与第三物生菜共享词元。不要引用 q4/g4 steps.align，使用 q5/g5 aligned.npz 重放修复值。外接 hs8 用校准强度双向 1/14、3/14，事后窗口上限 12/14、7/14，均非自主编辑。
- 下一阶段固定名称交叉前缀和问尾，先验证同名改写的可迁移性，再在全分母和改写稳定子集比较真错名。新对象预报目标下限与近邻上限。逐位保存 U、D，交换提问 Q 和名称 K/V，检查下游转向来源。停止用裸余弦或同方向增大剂量认定身份。仅本地审计，未证持久性和容量。

## 213. P4654　同名跨问法与反传路径 [2026-12-26 00:09]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L15986) · [报告](tests/gpt5/result/p4654/README.md) · [逐题切换](tests/gpt5/result/p4654/viewer.html) · [表](tests/gpt5/result/p4654/tables.md) · [执行](tests/gpt5/result/p4654/execution.json) · [清单](tests/gpt5/result/p4654/final.json)。按 AGENTS §7.1 每阶段 Qwen3-14B 后 GLM-4-9B 串行。离线，未改底模或客户端。规则未变。
- 复用 P4653 139 物体与 38 教学方向，交叉 Object/Item 与两种问尾，仅 01/10 是新组合。旧 42 物体 hs8 同色跨名检索 83–84、83/84，四格实际学习三名双向仍均 0/14。问尾减前缀的增益绝对效应 −1.075/+.727，两模型相反。只换前缀时 B26–31 对增益变化的 QKV 联合恢复 .572/.344，换问尾 −.247/.021 跨零。
- q2/g2 保存逐位 U、D、E 与双向交换，q3/g3 为单因素更新前后，q4/g4 为四问反传种子交换。D(i,j)=J_iᵀb_j。名段 D 转向距离 .717/.623，固定十一色竞争权重仍 .715/.615，单换权重 .002/.016。停止只用竞争混合解释转向。外接 hs8 区间预报新两问 7/14、5/14，加回旧问 7/14、3/14，禁止计作参数改写。
- 下一步用新措辞分离问尾自身 K/V、提问残差与 MLP 对上下文雅可比的影响。同步预报增益与 D 方向，按最坏问法预报可行窗口和拒绝。仅本地审计，未证持久性或百万容量。

## 214. P4655　条件化反传、三路联合与输入预报 [2026-12-26 00:38]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16013) · [报告与图](tests/gpt5/result/p4655/README.md) · [区间表](tests/gpt5/result/p4655/tables.md) · [执行](tests/gpt5/result/p4655/execution.json) · [清单](tests/gpt5/result/p4655/final.json)。AGENTS §7.1 双模型串行，范围和规则未变，离线，底模与客户端未改。
- P4653 旧对象 90 校准、38 测四问，q1/g1 校准后封存，q2/g2 逐块自然与固定来向，q3/g3 双向问尾八格，q4/g4 反向随机、q5/g5 位置对照为追加探索。B8–13 至 B26–31 末位同尾换同色物相对同物换尾的响应优势由 +.156/+.065 到 −.178/−.285。名段不随之反转，四条随机末位来向也反转，停止据此断言颜色特异性。
- B14–25 末位反传方向距离净增 .430/.337，Gate 与 Up 的明显正投影和直通单位化项抵消。教学增益换尾 R，残差单换 .979/.966，三路联合 .998/.998，单换效应相加 −.740/−1.217。B26 仅换相同的 color is 位置残差，教学后绝对分差恢复 .952/.864，增益恢复 .657/.913。整段覆盖不能认定独立通路。
- 词嵌入交互预报 D 余弦 .134/.140，问法 .168/.152，边界 MAE 改善相对问法跨零。停止用共同基线双扣的高余弦解释个体预测。下一步单词独立变动、多目标与协方差匹配负控，未见对象和新问法双留出，从早层预报末两词如何继承差异及联合效应，再回未教异名与同色双向保护。

## 215. P4656　单词变化、功能预报与跨名救援 [2026-12-26 01:05]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16042) · [报告与图](tests/gpt5/result/p4656/README.md) · [区间表](tests/gpt5/result/p4656/tables.md) · [执行](tests/gpt5/result/p4656/execution.json) · [清单](tests/gpt5/result/p4656/final.json)。AGENTS §7.1 双模型依次执行，离线，客户端和原权重不改。长期规则未变。
- 90 物体训练、38 物体中英两名四问留出，仍为旧库。q1/g1 至 hs8 封存系数，q2/g2 全维内积与传播，q3/g3 四目标来向错配，q4/g4 单词双向残差交换，q5/g5 开封后追加跨名救援。B13 联合单换响应预报胜均值、词形、B7。扣公共变化 R 英 .210/.188，中 .163/.144。末位反转在梯度错配下仍存在。B26 只换 color is 的残差恢复英文 typical/usual 对蓝色分差影响 .954/.974。
- B13 擦除后真名称救援胜同色错物及等幅错物，但相对训练均值仅 Qwen 中文名受体明确。停止由相似或整量救援判定自主身份。下一步新样本同类同色等长，分拆 hs8 物名与问尾贡献，事前预报去公共方向的残差并在原模型只救该残差，比较强基线和副作用。

## 216. P4657　去公共方向后的跨名救援与 hs8 双来源 [2026-12-26 01:26]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16069) · [报告和图](tests/gpt5/result/p4657/README.md) · [主表](tests/gpt5/result/p4657/tables.md) · [追加表](tests/gpt5/result/p4657/extra_tables.md) · [执行](tests/gpt5/result/p4657/execution.json) · [清单](tests/gpt5/result/p4657/final.json)。对读 AGENTS §0、§7.1，长期规则未变。离线，双模型各阶段串行，底模、客户端及 GLM5 台账未改。
- 旧38物另列，新增同类别同标色双分词器逐名型等长日常47对25类、植物36对36属，双模型两物双名两问全对仅11对、2对。前两阶段先到 hs8 冻结核岭系数，再交叉物名与其后位置，存 in8、write、in14、四格分数。B13 去六个公共方向，日常英/中受体联合预报 r 的 R 为 Qwen .251/.274，GLM .233/.283。B13 英文名物名来源平方占比 .264/.541，最终十一色换词响应 .718/.675。仅换 B13 残差复现完整 hs8 换名 R .031/−.055。
- q3/g3 的16格干预，日常真名胜错物及等幅错物，双向绝对救援未过。q4/g4 追加探索只擦配对差 D，四分之一强度跨名恢复 R 英/中 Qwen .199/.081、GLM .108/.092，植物未复现，严筛日常两格跨零。已有正负端点能预报中间剂量，不能称输入盲报。停止用全量移植认定自主身份。
- 下一步新类和新问法提前预测 D 的下游对齐与代价，固定剂量和强对照。对完整 hs8 交换反向钳制 B13 残差，区分其他位置继承、后段重读与该处必要性。优先复用现有状态，不重采同一问题。

## 217. P4658　跨名剂量预报与 B13 反向钳制 [2026-12-26 01:42]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16124) · [图与报告](tests/gpt5/result/p4658/README.md) · [区间](tests/gpt5/result/p4658/tables.md) · [执行](tests/gpt5/result/p4658/execution.json) · [清单](tests/gpt5/result/p4658/final.json)。AGENTS §0、§7.1 既有规则沿用，双模型串行，本地完成。
- 复用旧47对训练并补 hs4。新人工典型色 215 物，Subject + Its normal/usual，95 对等长，双模型共同合格 37 对20类，其中新类20对11类。01:35:27 封存 A、B、剂量。q2/g2 真实救援 R，固定¼ Qwen 英/中 .200/.226、GLM .166/.116，四格均胜零与反向。新类 GLM 英区间跨零。hs8 选量 .204/.287 与 .060/.003，联合门失败。中文 A 有改善，B 分别高估和低估。
- q3/g3 固定 hs8 换名，hs14 三位置八格，后续物名重读沿总变化投影 .820/.805 与 .646/.700，钳回 B13 末两词 r 仅逆转 .048/.055 与 .015/.034。已修正初算换词参照并用逐色边际重核。停止以单处写入解释整体调用。
- 复用 in8、in14、swap_write、pairs 与封存结果，下一步交叉重读和 D 小步，研究受体局部导数如何调制成本。预报夹角与对数增益，同场比固定¼、直接回归与向量预测，另留新类别新问法。

## 218. P4659　物名重读与双方向局部度量 [2026-12-26 02:08]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16177) · [报告与双图](tests/gpt5/result/p4659/README.md) · [区间](tests/gpt5/result/p4659/tables.md) · [预测](tests/gpt5/result/p4659/forecast.json) · [运行](tests/gpt5/result/p4659/execution.json) · [清单](tests/gpt5/result/p4659/final.json)。对读 AGENTS §0、§7.1，长期规则未变。双模型串行，离线本地复核。
- P4658 旧 95 对补测并训练。新 Sample + A common/typical color is，235 候选，107 对，双模型共同合格 38 对 22 细类，去同侧共享词片余 13 对 11 类。02:00:37 封存。新材料已开封。固定 hs14 问尾，B14–39 换同色配对物名或断读，d、v 两向 ±⅛、±1/16，断读后再换名最大差 .000023。换物后异名步余弦 .688/.657/.791/.750，断读后搬用原响应四格点值均不如零。转向占换物误差 61%–86%（探索）。
- 按 Qwen 英中、GLM 英中，固定异名 ¼ 的十一色 R 为 .145/.206/.126/.140，均胜 −¼，GLM 英对零区间跨零。hs8 选量 .058/.203/.040/.114，A、B 与实测联合门失败。米饭英文补满 Qwen .643、GLM −2.998。只测局部功能，不证明自主寻址或精确编辑。
- 优先复用 q3/g3 的 out.npz、d.npy 及 q2/g2 的 h0/4/8、in14、write，查 *_stability.json 和 *_transfer.json。停止只调全局增益。按竞争色预报 x 与有符号响应，冻结低秩转向与标量对照，在新材料上固定方向轮换多个参照，再分别换物名 K/V。

## 219. P4660　固定目标轮换参照、物名 K/V 与六方向雅可比 [2026-12-26 02:35]

- [台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L16234) · [报告与三图](tests/gpt5/result/p4660/README.md) · [区间](tests/gpt5/result/p4660/tables.md) · [运行](tests/gpt5/result/p4660/execution.json) · [清单](tests/gpt5/result/p4660/final.json)。已核 AGENTS §0、§7.1，长期规则沿用。离线本地双模型，初版算术复核漏交互已修正，主计算未变。
- 训练 P4658 的 95 对。新问法 Item + The standard/typical color is，331 候选，双模型共同合格 163，64 对，三参照齐全 108 个受体 30 类，新增名称 30 个 10 类。02:28:45 预测封存。原首色只覆盖 6 色，十一色均计分。B14–39 按层换物名 K/V，异色 V 对称投影份额 .766–.810，K、V 单换相加余差相对能量 .501–.660。
- 六方向导数变化逐对象事后秩二保留 .863–.898，训练共享输出秩二 .351–.415。hs8 秩二有符号预报四格 R 均负。追加同物同参照实测两条，另外四条的能量投影保留 .513–.617，训练共享 2×4 系数预报 R 为 .094/.119/.046/.030，需独立验证。
- 复用 q1/g1、q3/g3 的 scores.npz、*_probes.npy、*_partial.json、*_margins.csv。新问法材料已开封。下一步固定目标与探测方向，跨未测参照验证两条推四条，比较受体公共基和读取条件化基。单列真实响应输入与浅层提前预报，补稀缺首色、同类等长与供体留出。

## 220. P4661　输入嵌入与浅中层路由联合图谱设计 [2026-12-26 02:51]

- [研究设计](research/gpt5/docs/AGI_GPT5_MEMO.md#L16310)。核对 GLM5 P4252 的 18 类/域轴和 Qwen 的独立 248 名词静态嵌入图。P4252 取 P4246 句末隐藏状态，主层 L39，模型间 Mantel ρ=.824。静态图英文多词片取首片，先补完整分词口径。P4565/4566 有自然群体路由与部分因果检查，P4660 有后段 K/V 开关和局部低秩条件依赖。
- 下一阶段优先在同一批对象、问法、词位上用原始数据并列输入近邻与浅中层响应，交叉控制词片、词义、类别、颜色、位置。先查 P4565/4566 与 P4660 的可对齐材料和缺格。保留有符号分差，以及自然共现、路径归因和原模型干预的证据类型。按对象、供体家族与模板留出，检验近邻映射及同物跨参照复用，再拟合局部公式。颜色优先与可比属性对照沿用。
- 区分共有参数、自然路由重合、功能可替换、训练迁移。输入嵌入直接梯度按词元行，具体更新按上下文、误差与实现。训练机制的可逆对照复用 P4651/4652。第 0 节第 17、18 条与 §7.1 沿用。本相只做资料复核和研究设计，无新增模型实验、中心或客户端操作。

## 221. P4662　输入与问尾的同类近邻关系 [2026-12-26 02:58]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16337) · [中心化图](tests/gpt5/result/p4662/strict.png) · [原始图](tests/gpt5/result/p4662/raw.png) · [矩阵索引](tests/gpt5/result/p4662/index.json)。离线 CPU 复算 P4660 q2/g2 自然状态，未碰客户端与中心。p4662_atlas.py 和 p4662_review.py 已执行，脚本与上游核验见 audit.json、review.json。
- 两模型、两种物名、同色等长、无共享物名词片且参照同一批跨类对象，严格子集 19 对 18 细类。B13 问尾写入同类更近 16–18 对，未中心化 15–18 对。番茄汁和樱桃酱同类优势强，树苗和松针中心化四格反向。输入与 B13 逐对优势秩相关 .000/−.177/.070/.442，组均值与配对强弱分账。开封材料探索，状态相似不证明共享路径。
- 下一轮补跨颜色交叉与整名逐片顺序，按同一对象分别测 QK、V/O、Gate×Up 的有符号贡献和因果可替换性。按家族与问法留出，若仅几何重合则查下游汇聚，不按角度认定路由。AGENTS §0 及 §7.1 沿用。

## 222. P4663　双模型逐层写入与上游破坏后的救援 [2026-12-26 03:40]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16366) · [B0–19 图](tests/gpt5/result/p4663/atlas.png) · [因果对照](tests/gpt5/result/p4663/causal.png) · [救援](tests/gpt5/result/p4663/rescue.png) · [校验](tests/gpt5/result/p4663/final.json)。沿用 AGENTS §0、§7.1，离线串行，两模型各 1986 自然题和 152 个干预受体。主轮 q1/g2、追加 qr/gr，g1 融合投影接口已修复。未更新客户端。
- P4662 的 19 对旧对象新问法，B13 末位同类相似优势 .276/.344，直接 MLP 项 .220/.297。B8–12 换物名 V 同类比跨类同色少损失十边际 RMS .275/.835。番茄汁在 GLM 反向。先破坏 V 再恢复候选 4 头和 128 单元，误差降 6.6%/1.5%，比等幅活跃组好。全恢复 B13 末位新增计算仅降 7.9%/1.1%，恢复 hs14 末位完整状态降 15.6%/17.1%，全部非物名位置降 57.7%/66.3%。恢复条件独立比较。
- 停止把末位相似性当作路径充分性。继续用 B8–12 跨类 V 破坏，hs14 其余提问位与末位、物名等预算交叉，分离 B14 以后重读。独立类别与新模板、同类异色及跨类同色配平，防止类别先验。逐物表见 [Qwen](tests/gpt5/result/p4663/qwen_objects.csv) 与 [GLM](tests/gpt5/result/p4663/glm_objects.csv)。新问法与事后追加均限本面板。

## 223. P4664　多位置救援、重读与类别复用 [2026-12-26 04:26]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16389) · [位置与重读](tests/gpt5/result/p4664/positions.png) · [逐物](tests/gpt5/result/p4664/objects.png) · [类别×颜色](tests/gpt5/result/p4664/cross.png) · [校验](tests/gpt5/result/p4664/final.json)。AGENTS §0、§7.1 继续有效，离线 CUDA 两模型串行，未改客户端或权重。q1/g1 主干预，qs/gs 资格，qx/gx 扩样干预。旧五格与后读边界核验最大误差 <.00002。
- 固定 B8–12 跨类同色物名 V 扰动。P4663 旧 38 物，两名称两问，hs14 六组 64 格及逐词片。usual 问单救 color 消除 36.5/44.8% 十边际误差，末位 15.6/17.1%，五问位 57.7/66.3%。后续四段物名 K/V 全恢复，问句受扰时增益 21.7/22.3 点，问句恢复时 42.3/33.7 点。主问后读贡献峰值 B26–31/B20–25，未证统一主段。RMS 交互不能直接解作通路增益。三组以上 42 格位移同题二阶重建误差 5.0/5.8%，另一问系数 67.5/67.5%，另一名称系数 102.2/78.8%。停止把同题拟合当可迁移定律。
- [411 个候选](tests/gpt5/result/p4664/words.json) 中 [240 物 351 组](tests/gpt5/result/p4664/matches.json) 做 normal 新问四参照。等长无目标词片重叠，异色固定竞争色。跨类减同类漂移同色 +.188/+.402，异色 +.134/+.420，双模型全合格 207 物同向。扩样只测 V，类别可替换不证明个体身份。继续做提问角色×位置×距离正交化、固定参照仅换目标名称与反向对照，先用未干预早期状态预报有符号联合位移，类别与模板留出后再做因果复核。

## 224. P4665　跨名称与问词位置、浅层交互预测 [2026-12-26 04:43]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16421) · [几何](tests/gpt5/result/p4665/geometry.png) · [等幅替换](tests/gpt5/result/p4665/identity.png) · [位置](tests/gpt5/result/p4665/position.png) · [预报](tests/gpt5/result/p4665/predict.png) · [校验](tests/gpt5/result/p4665/final.json)。AGENTS §0、§7.1 不变，离线双模型串行，q1/g1 主轮、qe/ge 追加，未动权重及客户端。
- 57 物 10 类，双名与目标等长无共同词片、同色，取异语言供体。真异名比同类他物余弦优势由嵌入 .042/.041 到 hs8 .226/.193。B8–12 物名 V 替换，真异名少漂移 .205/.425。逐块逐片等幅后仅 .035/.085，均跨零，随机打乱反而更少漂移。类别优势等幅后 .038/.240，仅 GLM 区间为正。停止由漂移小直接推断跨名身份。
- 两个槽位的 color 单救均优于对应修饰词。只推远 is 一格，color 绝对救援增益 +.029/+.145，填入 here 相对空位 −.114/−.416。位置与内容分开。整类留出、两端排除重合后，自然嵌入、hs4、hs8 联合预测三对交互，normal 相对零的平方误差下降 −7.15/−10.88%。不要仅以几何相似预报个体功能。接续用相同供受体，分解 V 差、注意力份额和 O 写入，配平实际写入后做多随机方向与有符号救援，在竞争色冲突下验证功能差异。逐物 [Qwen](tests/gpt5/result/p4665/qwen_items.csv) · [GLM](tests/gpt5/result/p4665/glm_items.csv)。

## 225. P4666　同一写入如何被不同问题调用 [2026-12-26 04:54]

- [路线审查与实验设计](research/gpt5/docs/AGI_GPT5_MEMO.md#L16455)。本轮只做方案，沿用 AGENTS 第 17、18 条及 §7.1。P4593、P4663 已有逐头归因和救援。取消下一轮全头重新排名，实际 O 等幅只作定位混杂的对照。P4665 的小漂移有下游不敏感这一替代解释。
- 优先同物不同部位颜色。提问后置时固定完全相同的早期物名写入，交叉上游消融与候选下游群钳制，用相同颜色分差比较问题对因果作用的改变，配前置问词、同义改写、距离和符号反向对照。先按类别与模板留出预报作用方向，再测双向阻断与救援。同预算比较固定共享、条件化共享和独立群，报告预测、成本及保护。逐层检验稀疏性。
- 复用 [P4627](tests/gpt5/result/p4627/README.md)、[P4620](tests/gpt5/result/p4620/README.md) 三属性材料。叶序先过事实配对及无物名基线。西瓜为讲解示例，P4563 旧等幅组未纳入西瓜。新面板先检验行为与配平。暂无跨任务通用结论。

## 226. P4667　固定物名写入，分开下游写入变化与读取变化 [2026-12-26 05:18]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16480) · [方法与复算](tests/gpt5/result/p4667/README.md) · [交叉搬运](tests/gpt5/result/p4667/exchange.png) · [配平](tests/gpt5/result/p4667/contrast.png) · [群图谱](tests/gpt5/result/p4667/atlas.png) · [本地清单](tests/gpt5/result/p4667/final.json)。执行 P4666 设计，AGENTS §0、§7.1 不变。离线双模型串行，qd/gd 开发、qt/gt 主测、qx/gx 追加。未动权重及客户端。
- B12 物名末片 256 单元写入在各后置问题固定。14 个皮肉物体、98 株植物留出，主模板 322 问。B20、28、34 的末位 64 单元匹配组均比同域其他问组影响更大，配平实际写入后仅 Qwen B34 总体区间为正。逐对看 B34，花色与叶序两模型保留配平差异，皮肉都跨零。叶序与叶色未胜无名先验。
- 同物跨问交叉搬运，按两顺序平均拆分修正向量和后续读取。花叶红减绿差的写入投影占比 B20→34 为 24→98% / 23→83%，换词同向。独立层与群，不能排除后续层数变少。B34 单救十一色误差下降 9.83%/3.62%。U 消融令主模板原正确题失去正确仅 2/111、0/87，未证明行为救援。开发问均值预测有符号群作用未胜同域基线。
- 停止凭影响大或靠近输出认定专属功能。复用两模型逐题表与 D*.npz。下一步对照共享群及等幅随机方向的剩余深度效应，校准双模型无名失败、近边界、同物多部位反向事实，等总字典预算预测方向并检验联合救援及未问属性保护。

## 227. P4668　写入方向、受体和剩余计算深度 [2026-12-26 05:50]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16515) · [复算](tests/gpt5/result/p4668/README.md) · [等幅深度](tests/gpt5/result/p4668/depth.png) · [跨层搬运](tests/gpt5/result/p4668/transfer.png) · [跨属性识别](tests/gpt5/result/p4668/reuse.png) · [读取图](tests/gpt5/result/p4668/atlas.png) · [校验](tests/gpt5/result/p4668/final.json)。AGENTS §0、§7.1 不变，离线双模型串行，未动权重及客户端。
- P4667 题型五群合并等幅，B20/28/34 来源×注入位置×0/2/5/全程。旧 98 株花叶红减绿，B34−20 全程写入投影增加 57.9/45.7 点，同五层 +34.8/42.0 点，扣三组保角随机后 +22.1/+32.0 点。预设 5000 重抽下界均正，10 万次 Qwen 下界变 −.34 点。十一色联合 GLM 区间跨零。固定 B20 来源同五层换到 B34，变化 −23.7/+26.7 点。停止由深度单独预报特化。跨层搬运、末态拼接均为反事实。
- 每模型 1550 输入。七个群相对响应在新 80 株双名上 B34 识别四问约 66–69%，36 对同色跨名身份仍跨零。120 株花季仅 30/31 株答对，无名均 30。下轮以换词和同词换焦点检验响应模式，固定来源分解末态梯度与传播增益，先扩双模型均答对的异值材料，再预报分差方向并验证近邻保护。使用 q/g 的 effects.npz 复算，避免重复采集。

## 228. P4669　同词换焦点、读取方向与末位救援 [2026-12-26 06:54]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16557) · [协议与复算](tests/gpt5/result/p4669/README.md) · [梯度](tests/gpt5/result/p4669/formation.png) · [中点与救援](tests/gpt5/result/p4669/compare.png) · [跨属性](tests/gpt5/result/p4669/atlas.png) · [清单](tests/gpt5/result/p4669/final.json)。离线双模型串行，AGENTS §0、§7.1 不变。未改动权重、客户端。
- 每模型 3632 主试和 1096 追加。花叶 98 株同词两序，A→B 末位梯度辨焦点 B28 100/99%，Unknown 方向也 100/100%。C 先列选项再给指令 98/93.9%。末位中点后保留原十一色差 B20 96/87%，B28 23/6%，GLM 的 C 在 B20 已仅 23%。B28 五群联合救回原正确题 17/61、18/66 次，均涉及 14 株。33 株异值花叶题双答正确仅 30/132、29/132，跨名同色尚无稳定复现。
- 复用 q/g 的 formation.npz、gradient*.npy、scores.npz，qx/gx 为 C。下轮先补双模型原答对且无名失败的反先验材料。固定末位分离指令、候选和物名再读，测试 B20–28 与 GLM 后置指令的更早窗口。预报个体分差与保护同色近邻，停止凭焦点可辨认定个体绑定。

## 229. P4670　P4649–4669 机制综述与 B28 救援逐题复核 [2026-12-26 08:34]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16588) · [理论与实验设计](tests/gpt5/result/p4670/README.md) · [图](tests/gpt5/result/p4670/review.png) · [逐题交集](tests/gpt5/result/p4670/review.json) · [复核](tests/gpt5/p4670_review.py)。沿用 AGENTS §0、§7.1。离线旧结果复核，无新增模型实验。
- 无名也对的叶色题占 B28 五群救回的 15/17、15/18。局限到原对且无名错的受损题，救回 2/14、3/9。双模型共同原对且无名错 16 条 7 株，只有一条共同受损和救回，随机方向或共同群也能恢复此例。按展开后任务行定位，原材料 i 不可作行号。
- 先用独立问法扩充同类异值、同色异物、跨名、非绿叶反例，保持全体与资格分母。预报固定色对的物体×属性交互，按家族和问法留出，再固定末位交叉检验指令、属性词、物名后读的因果作用。若无名或等幅错物可解释，停止升级个体绑定结论。两项长期验收仍待证。

## 230. P4671　同色错物可救回答案，真别名更能恢复竞争分数 [2026-12-26 10:55]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16630) · [原理与执行](tests/gpt5/result/p4671/README.md) · [筛选](tests/gpt5/result/p4671/registry.csv) · [新问交集](tests/gpt5/result/p4671/confirmed.csv) · [配对](tests/gpt5/result/p4671/comparison.csv) · [复核清单](tests/gpt5/result/p4671/final.json)。沿用 AGENTS §0、§7.1，离线 CUDA 先 Qwen 后 GLM，未动客户端和模型参数。自然重放与位置平移误差 <.000041。
- 日常 411 个物体中严格双名 137 个，双模型另两问都对 100 个。植物 2133 株中严格同属异色 0 对，Unknown 花色均答白。稳定补充组 5 属 25 对仅 2 属 3 对新两问都过，不并入严格。花色同科跨名恢复优势区间跨零。番茄与茄子是常用名对照，不能补入植物独立物种。
- [关系与 K/V](tests/gpt5/result/p4671/routes.png) · [提前预测与八格](tests/gpt5/result/p4671/access.png)。同类同色跨名整名余弦优势至 hs[8] 达 .335/.283。阻断后真名救回 43/46、68/72，错物也救回 43/46、65/72。十一色分数保真差异主要随 V，供体未等幅。严格主问仅 13 类，未过 20 组门槛。去标注色后双模型同配对同向 150/175，按物体编号互斥 33/35，属[事后探索](tests/gpt5/result/p4671/common.csv)，留类预报调用强度仍弱。
- 下一步先补独立类别、同属异值及多个无名对照。新模板和互斥物体上预先锁定十色残差，等幅 V 真名、错物、随机方向交叉检验，提前预报接近竞争边界时的有符号分差及额外救回。若同色错物能解释则停升身份结论。暂不重跑逐头排名，百万容量与双向重载编辑均未验收。

## 231. P4672　固定受体 K 时的等幅 V 替换与跨名竞争边界 [2026-12-26 11:21]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16677) · [实验与恢复](tests/gpt5/result/p4672/README.md) · [新主题](tests/gpt5/result/p4672/new.csv) · [逐题](tests/gpt5/result/p4672/cases.csv) · [清单](tests/gpt5/result/p4672/final.json)。依 AGENTS §0、§7.1，本地离线先 Qwen 后 GLM，未动权重和客户端。逐格相对范数误差 <2.4e−7，重放误差 <.000036。
- [主结果](tests/gpt5/result/p4672/effects.png)。新 27 主题 154 物体 616 行，B8–39 等幅 V 去标注色后真译名比同色错物少 .597/.429 RMS 误差，26 个主题共同为正。真名救回 178/219、121/165，错物 167/219、103/165。两模型双名两问都对仅 31 个。目录同属异色真异名子集仅 48 行 4 属，优势区间跨零。另 52 行是同名重放。
- [互换接收者](tests/gpt5/result/p4672/reversals.csv)为事后探索，74 对物体 234 组合中 136 组同时双向偏好真名。[预报](tests/gpt5/result/p4672/prediction.png)整名 hs8 降分差误差 22.2/14.6%，与末片差异跨零。换问尾改变 98/308、181/308 个赢家，GLM 第二问白色 205/308。
- 下一阶段预注册互为同色错物的接收者×供体×问法，分离日光、格式与等义改写。对象和问法双留出，比较物名、问尾、相加和交互预测，固定 V 换 Q 与问句状态，验有符号边界变化及额外救回。固定问尾色偏可解释时停止升级身份结论。

## 232. P4673　固定 V 后问尾状态与查询的联合作用 [2026-12-26 16:06]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16723) · [协议和结果](tests/gpt5/result/p4673/README.md) · [因果图](tests/gpt5/result/p4673/causal.png) · [资格表](tests/gpt5/result/p4673/qualifications.csv) · [清单](tests/gpt5/result/p4673/final.json)。依 AGENTS §0、§7.1，本地 CUDA 先 Qwen 后 GLM，未改客户端与参数。
- 新 24 对物体、96 名，32 格。仅换问尾末位前 K/V，自由重算 Q，焦点变化恢复 99.5%/85.9%，钳回原 Q 后 65.1%/49.2%。外部五格等幅同物译名十色误差优势 .189/.121。交互预测未胜加法。高恢复可包含错误答案。
- [问法复核](tests/gpt5/result/p4673/order.png)。内外异色 78 名的基准两问都对 4/5 名，直接问 39/29 名，交集 23 名，属于事后诊断。直接问法下换 S 钳原 Q 恢复 90.2%/91.5%，放开 Q 在两问都答对的子集上复现另一问答案 78/78、58/58。补测首次索引错误已另存，更正后两模型从头跑，复核看 qd2、gd2。确认新问法需另留材料。
- 下一步先扩同名双问均对的直接问法，再跨物体交换同一问句状态、同物换焦点，交叉钳制 Q 和直读物名 V，验证 S 是否携带本物内容。用独立对象和措辞预测个体响应及边界。停止把换问恢复率直接当身份或部位知识准确率。

## 233. P4674　跨物体焦点差分与受体差异 [2026-12-26 22:07]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16767) · [报告](tests/gpt5/result/p4674/README.md) · [交叉](tests/gpt5/result/p4674/R.png) · [预报](tests/gpt5/result/p4674/forecast.png) · [校验](tests/gpt5/result/p4674/final.json)。AGENTS §0、§7.1 对读，离线串行 Qwen3-14B、GLM-4-9B，原始参数。
- 新 40 对 80 物、160 名，1 个资格问法和 2 个主问法。固定物名 K/V、末位 hs8，B8–39 只移植供体问尾 K/V 的内外差，放开 Q 的分数恢复 93.85/81.32%，优于整换 84.48/66.38%，钳原 Q 后差分 81.56/65.17%。组内两物细差探索恢复 73.97/17.61%。无籽西瓜借蜜瓜差分，中文名 GLM 外转内成白。异色106名中两模型资格交集仅5，三问均对2。
- 真实差分要读供体两次全程。hs8 整名核预报干预去公共响应 20.8/14.1%。焦点核对竞争边界劣于加法。下一步只用训练物体估计共享差分，留出词汇和问法，交叉改变受体 S 与物名 V 来源，加入随机、反向和错误部位对照。重点看组内细差与真实答案，停止把移植当成提前预测。

## 234. P4675　模板抵消、选择性读取与多路径解释 [2026-12-26 22:32]

- [研究记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16808) · [设计与判据](tests/gpt5/result/p4675/README.md)。理论复核，AGENTS §0、§7.1 对读。P4674 的差分由外部相减后逐层注入，不能当成模型主动抵消模板。中文无籽西瓜在 GLM 第一种主问法中，借蜜瓜差分钳原 Q 为红、重算为白。
- 先预检双模型内外异色事实，正交改变措辞、真实焦点、最后提及部位。沿全层测措辞差收缩、任务读出和单元群功能。只在一个边界注入训练得到的操作，之后自然运行。留出焦点词与物体家族，按个体交互和答案裁决。若双指令行为差则只解释指令处理。暂停以提高全层搬运为主的路线。

## 235. P4676　统一计算与语言模式的条件化分工 [2026-12-26 23:05]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16830) · [方案与实例](tests/gpt5/result/p4676/README.md)。对读 AGENTS §0、§7.1，沿 P4674 原件和 P4675 的三种解释。讨论轮。统一目标和层内共享参数允许不同的实际梯度、注意力和单元功能。模板中同时存在目标角色与可忽略的措辞。
- 下轮先校准角色与位置交叉。目标是否在首槽 r、内侧是否在首槽 p 各取 ±1，真实内问是 rp=+1。按物体比较四格交互、匿名先验、反向配色和十一色赢家，留出新词、新物体和语序。再追自然路径和单处干预，区分主动收缩、选择性读取与多路径。若双指令失败只诊断任务选择。停止将外部相减直接视为模型模板抵消。

## 236. P4677　角色、顺序与共享操作 [2026-12-26 23:36]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16852) · [口径和实例](tests/gpt5/result/p4677/README.md) · [全层状态](tests/gpt5/result/p4677/atlas.png) · [原生头与单元](tests/gpt5/result/p4677/native.png) · [边界与干预](tests/gpt5/result/p4677/boundary.png) · [本地清单](tests/gpt5/result/p4677/final.json)。对读 AGENTS §0、§7.1，规则未改。本地 CUDA 先 Qwen 后 GLM，跳过中心，未改参数或客户端。
- 旧物体新条件。106 个内外异色名称直接四问全对 37/18，双指令八问全对均零。观察到角色×部位顺序信号，通常过不了固定偏向。仅 Qwen B18 在双指令有局部抵消迹象。措辞影响未低于焦点两成。直接问 B28 共享群钳制损失 .337/.024，后者区间跨零。措辞专群未双向分离。
- 给定切换符号的开发共同操作在 hs[28] 一处注入，直接问十一色恢复 .826/.456，双指令 .059/.035。探索扣共同变化后直接问 .728/.209，换同组错物 .115/.052。停止用未过行为门的双指令细筛神经元。先校准自然单目标、加干扰、双角色等末尾问法，加入反向配色和新对象。检验早层能否自己决定方向与剂量，分开预测固定偏向及个体增益、实际十一色边界和保护。

## 237. P4678　早层预报与句末共享操作 [2026-12-27 00:20]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16905) · [协议实例与结论](tests/gpt5/result/p4678/README.md) · [方向与救援](tests/gpt5/result/p4678/atlas.png) · [剂量](tests/gpt5/result/p4678/switch.png) · [跨句式](tests/gpt5/result/p4678/transfer.png) · [本地核验](tests/gpt5/result/p4678/final.json)。对读 AGENTS §0、§7.1，长期规则未改。按用户指令跳过中心，未改参数与客户端。
- 同一批留出物体，两种新干扰顺序通过四问仅 18/5 名，未过20组资格。B24–27 句末注意力均值钳制使 D 由 1.784/.699 降到 .570/.429，补回沿 d 的损失后 1.441/.593。B28 共同群损失 .218/.037。个体响应仍有 67.6%/81.1% 的投影归于残差及后续计算。hs14 预测固定 +d 个体变化 R=.244/.260，胜嵌入未胜同层均值。预测符号配固定剂量带来同色损伤，非精确保护。
- 主问法 hs14 符号 634/640、640/640，前二词 is 规则也满分。追加两个部位前四词相同的问法后，目标在后与在前分别 318/161、61/316（各除320）。hs28 单条读出 100%/100%、95.9%/86.9%，属探索。停止在旧模板继续优化方向分类器。下阶段用新对象和句式冻结 hs14–20 选择与 hs24–28 放大交叉测试，控制局部词串，提前预测初始边界和所需剂量，按等成功率比较损伤。

## 238. P4679　固定槽序下的角色选择、放大及单方向边界 [2026-12-27 00:43]

- [记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L16994) · [协议和龙眼实例](tests/gpt5/result/p4679/README.md) · [角色](tests/gpt5/result/p4679/roles.png) · [分支干预](tests/gpt5/result/p4679/causal.png) · [上界](tests/gpt5/result/p4679/limits.png) · [保护](tests/gpt5/result/p4679/protect.png) · [核验清单](tests/gpt5/result/p4679/final.json)。对读 AGENTS §0、§7.1，规则未变。本地先 Qwen 后 GLM，按指令跳过中心，未改权重与客户端。109 文件复核，保留约4.26 GiB，清除本轮字体缓存85845字节。
- 48个新典型物体、12组材料四格。动词提示 hs20 角色读出92.2%/100%，后置序号52.3%/64.1%。日常异色前置强资格仅3/6组，后置0/0。仅作诊断。晚窗 B24–27 末位 P、V、MLP 联合钳制使 D 从 .562/.667 降至 .198/.155，补 d 达 .392/.409。GLM 材料补 d 胜随机仅 .003，区间跨零，原对116行任取九档也只切中21行。hs20 个体响应 R=.159/.218，首次剂量命中11/69、5/84。等切换损伤差均跨零。不能推断持久保护。
- 复用 {q,g}/site.npz、forecast20.npz、arms.npz 和 *_limits.json。停止扩大单方向剂量。先在新对象和新材料组校准双向资格，控制长度及指令位置，固定接收者交叉恢复 d、正交内容残差和错物等幅残差，提前预报首个阻挡色及胜过全部竞争者的区间。沿用等切换损伤，报告不可达行。旧面板已开封。


## 239. P4680　同向输入的单元反号、跨材料迁移和第三色预报 [2026-12-27 01:13]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17081) · [输入、协议和审计](tests/gpt5/result/p4680/README.md) · [同一单元](tests/gpt5/result/p4680/neuron.png) · [分量](tests/gpt5/result/p4680/transfer.png) · [起点和目标](tests/gpt5/result/p4680/roles.png) · [同色异材料](tests/gpt5/result/p4680/color.png) · [预报](tests/gpt5/result/p4680/predict.png) · [核验](tests/gpt5/result/p4680/final.json)。AGENTS §0、§7.1 复核，规则未变。Qwen3-14B、GLM-4-9B 串行离线，按指令跳过中心，不改权重和客户端。122 件约 5.30 GiB，清除本轮字体缓存 85845 字节。
- 新 24 组 1152 行异色珠子，固定原问前文，仅动 hs[28] 末位。旧共享轴投影 A 目标胜出 20/18，正交残差 R 1026/914，联合 1025/911。联合直接带入另一问末位，R 混有角色、句式及颜色。保留供体目标材料胜双错 +2.155/+4.328，保留起点也胜 +2.161/+1.456。同色异材料无重叠词元补测 624 行 +1.893/+4.258。自然换序赢家一致 93.9%/91.0%，只搬另一顺序残差却仅切对 361/827 行。固定 +d 的 B28 64 单元共同响应能量 70.0%/71.8%，Qwen 14250 可反号，群体钳制的优势未一致迁移到联合切换。
- 先封存 hs20，联合边界 MAE 3.590/2.461，第三色 26.6%/30.9% 低于均值 30.0%/33.1%。预报未过门。事后联合对 R 在 88.9%/78.8% 切换下损伤差均跨零。不能推断保护、身份或持久编辑。
- 复用 q/g 的主 arms、site、forecast、plus_products 与 *_tables.md。原 extra.json 及 q/g 四补充列 equal1/other1/equal2/other2 因材料转置作废，补测仅用 revised.json 与 qr/gr/revised.npz，已见 Qwen 主结果。用 p4680_report.py 统一复算，勿用裸 p4680_metrics.py 覆盖导出。新组先交叉角色词和语序，检验仅旋转与条件映射能否跨序重建。分开预报目标提升、原色下降及其他九色，先胜均值基线再扩，按高切换率配平同色损伤。停止单轴加量及把自身联合当作自主预测。


## 240. P4681　以跨层功能图谱和提前预测组织下一阶段 [2026-12-27 01:19]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17146) · [复核与阶段设计](tests/gpt5/result/p4681/README.md) · [证据图](tests/gpt5/result/p4681/map.png)。本轮为讨论与文献核对，无新增模型实验。AGENTS §0、§4、§5、§7.1 对读，长期边界不变，未动客户端及 GLM5 台账。
- 首先复用 P4680 的原序和换序四格，逐例连接十一色竞争、B28 群响应、hs[28] 受体及早层预测。区分自然一致、状态可移植和未测干预预报。禁止重复原四格或把相同名称的异批次样本直接串成因果链。Goodfire 群体发现仅为方法参照，实际层位和功能群须在两模型上各自验证。
- 下一步先建同一批题的已知边、缺边及反例清单。优先补后续材料与角色位置 K/V 独立控制、自然问题移除及仅保留群的因果证据。由深至浅回溯，由输入向前封存预测。新材料和新问法对比强基线、打乱图和无图模型，考核第三色、干预方向、边界误差及配平损伤。先自然部位色再同名跨属性，仍暂停推理、语法和多模态测试。


## 241. P4683　执行 P4681 图谱方案，跨语序转换、B28 三路与竞争预测 [2026-12-27 02:01]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17181) · [本地交互图](tests/gpt5/result/p4683/atlas.html) · [报告](tests/gpt5/result/p4683/README.md) · [层曲线](tests/gpt5/result/p4683/depth.png) · [换序救援](tests/gpt5/result/p4683/swap.png) · [三路](tests/gpt5/result/p4683/gates.png) · [核验](tests/gpt5/result/p4683/final.json)。AGENTS §0/§7.1 对读，长期规则未变。沿用 P4680 原件，P4682 为并行工作线，另取号。按指令本地离线，不改权重和客户端。等待租约后先 Qwen 后 GLM，两段 173/115 秒，86 件约 4.11 GiB，清理本轮字体缓存 85845 字节。
- 24 个新三元组，异色 1152 行。换序直移 405/760 胜，开发均值平移 961/796，平移后反射 375/44 未过门。描述段 K 仅 101/727、V 848/767、KV 1069/829，问尾 KV 409/822。预报与已知另一问状态的诊断分开。B28 三路全开相对全关边界 +1.246/+.466。固定 +d 选群稳健反号 3.28%/2.29%，对照 4.22%/1.78%，仅 GLM 过且依赖阈值。食盐例 14250 反号未达阈值。hs20 角色模型最高第三色 35.5%/31.8% 低于均值 38.1%/40.6%。R 与 J 配平后同材损伤差在 99.2% 下均跨零。
- 复用 q/g 的 last、delta、site、arms、kl、forecast 和逐题 *_new.csv。停止单纯加反射维数、筛反号单元。下一步用单问生成操作及幅度，去掉真实另一问，正交区分位置相位与材料内容；要求新角色、新问法和自然部位色上胜固定猜退化与同层强基线，单列改善方向召回和同色误伤。未验证跨名持久编辑或容量。


## 242. P4682　双模型跨层图谱首条条件化路径与反例 [2026-12-27 02:09]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17264) · [报告](tests/gpt5/result/p4682/README.md) · [自然图谱](tests/gpt5/result/p4682/atlas.png) · [末位重建](tests/gpt5/result/p4682/gap.png) · [两段重读](tests/gpt5/result/p4682/late.png) · [入口复核](tests/gpt5/result/p4682/entry.md) · [Qwen 逐题链](tests/gpt5/result/p4682/qwen_trace.csv) · [GLM 逐题链](tests/gpt5/result/p4682/glm_trace.csv) · [159 件核验](tests/gpt5/result/p4682/final.json)。P4682 先取号后于并行 P4683 完成，两套新增批次不能合并。AGENTS 长期规则未变。本地离线，双模型按租约串行，未改权重、客户端或 GLM5 记录。保留 10.58 GiB，清理重复件及缓存 975262037 字节。
- P4680 开发复用 768 行，双留出异色 32 对 512 问，同色异物 12 对 192 问。异色末位问题项持续超过语序项始于 hs25/21。同色也出现。主路径 B8–27 让提问段读互换记录，hs28 末位平方误差降低 99.47/99.38%，目标胜 148/397，补 B28–39 记录重读胜 450/410。切 B28–35 候选增量降为 43/83，仅留 425/372。补测同色受损 6/186、9/175。主试六项和补测八项过，原生全词表仅留群替代未过。hs20 人工角色特征点估计过，切断方向不敌恒猜，第三色优势跨零。输入分解探索只换嵌入直通差胜 15/12，前八层新增差 450/409，未配幅。收紧活跃匹配后 GLM 切断优势跨零，禁称唯一语义专群。
- 下一步沿同一问题比较单末位、加记录缓存、加问句缓存、两者兼有。先开发配平群数量、强度和变更范数，再在独立自然部位色和新问法中仅从单题输入生成角色、重读增益与第三色阻挡，盲报切断改善。停止只优化末位相似度及只按活跃排名选单元。复用各模型原生单元表和分支前缀，主试 both 为换序操作，补测 both 为换料两段联合，禁止混用。按材料对计有效样本。仍未证明自主跨名绑定、重载后精确编辑或百万容量。

## 243. P4684　四位置交叉、等幅入口与单题预报 [2026-12-27 02:53]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17341) · [报告](tests/gpt5/result/p4684/README.md) · [16 格](tests/gpt5/result/p4684/cells.png) · [等幅](tests/gpt5/result/p4684/dose.png) · [预报](tests/gpt5/result/p4684/prediction.png) · [深层群](tests/gpt5/result/p4684/groups.png) · [逐题对齐](tests/gpt5/result/p4684/aligned.csv) · [核验](tests/gpt5/result/p4684/final.json)。两模型串行，旧 P4682 留出转开发。新组合 704 行，旧物体新问法 128 行，入口复用 352 行。离线跳过中心，81 件约 2.24 GiB，清理 85845 字节。未动客户端、权重及 GLM5 记录。AGENTS 对读，长期规则未变。
- 依次 Qwen、GLM。四位依次为自然 hs28 末位、材料跨度并集、其余记录、问题前文。仅末位 151/398 胜，补记录 460/431，再加问题 462/455，各以 512 为分母。高幅救回新增差 235/217 胜，等幅放大直通差 7/3，逐位低幅胜出均未改善，分母 256。预测器移除人工标记但利用重复词，模板定位全中，最大路径预报 60.2/100% 未胜固定猜 73.8/100%。双色交互与十一色可反号，成对互换迫使固定双色奇对称。停止将对称性与固定猜视为学习规律。
- 下一步固定真实双部位与材料面板，交叉原词、同义、等距干扰，等位置幅度下旋转新增方向，预测每一路连续有符号增益与第三色惩罚，开发中位数和逐题反向操作同时验收。未解决跨名自主调用、编辑与容量。脚本 p4684_final.py 可只读核验。

## 244. P4685　隐含部位图谱与等幅方向测试 [2026-12-27 03:15]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17406) · [报告](tests/gpt5/result/p4685/README.md) · [跨层图](tests/gpt5/result/p4685/map.png) · [边际效应](tests/gpt5/result/p4685/paths.png) · [旋转](tests/gpt5/result/p4685/dose.png) · [歧义](tests/gpt5/result/p4685/clarity.png) · [核验](tests/gpt5/result/p4685/final.json)。本地双模型串行，跳过中心，115 件 5826196128 字节，脚本 p4685_final.py 只读核验。补测首次 B0 对照混入远距题，校正索引后过原门，保留 failed_qc 日志，清理半成品和字体缓存 644960213 字节。AGENTS 对读，规则未变，未动客户端、权重和 GLM5 台账。
- 依次 Qwen、GLM。每模型开发 768 行，主面板 2304 行，其中 24 对异色主检。原词/同义/切开前后答对 361/363/249 和 297/300/143，各 384 题。原距同义交互方向 hs8→28 余弦 .138→.990、.255→.984，原词全换时分别依赖记录缓存和末位较多。hs8 逐词位真方向对正交方向恢复 113 对 2、62 对 4（事后限双向正确 114、74）。等投影仍有 56、62/192 改判。事后切开显露问法在材料上改善，但自然异色内外同时对 GLM 仍 3/80。距离交互校正两模型均跨零。
- 单题预报三路平均误差胜全局常数、未稳定胜仅模板。第三色 174、464/1152，常数 193、334，两模型联合预测未过。全套表和原分数可复用。停止仅按平均余弦和剂量优化。下一步用新材料词根和新句式双留出、双模型自然双部位行为资格，按模板扣掉共同变化，检验 hs8/14/20 对等投影改判和第三色夺位的预报，加入多随机种子和等幅错物方向。未确认百万容量、精确编辑、普适语义方向。

## 245. P4686　自然物体部位切换与个体差异 [2026-12-27 03:49]

- [GPT5 记录](research/gpt5/docs/AGI_GPT5_MEMO.md#L17468) · [报告](tests/gpt5/result/p4686/README.md) · [跨层](tests/gpt5/result/p4686/geometry.png) · [正交来源](tests/gpt5/result/p4686/split.png) · [个体预报](tests/gpt5/result/p4686/prediction.png) · [逐题对齐](tests/gpt5/result/p4686/aligned.csv) · [清单](tests/gpt5/result/p4686/final.json)。双模型离线串行，跳过中心。首次开发输出核验函数类型错误，retry 保持原门，清理 306309713 字节，保留失败日志和重复件哈希。123 件 1382880724 字节。AGENTS 对读，长期规则未改，未动客户端及 GLM5。
- 固定同名物体只改末四位首词，开发32物，留出35异色+13同色。Qwen/GLM 在 hs14 扣共同后的同义检索均 35/35，但原词到隐含为 4/24（各35）。仅加嵌入差和开发共同新增差，与完整换问赢家一致 272/256（各280）。双模型同一问法内外全对仅6物10组。hs14 等投影错物比随机的绝对位移大 .740/.358，正交方向包含反向本物残差，事后分离两源，等幅强弱差 GLM 跨零。双留出固定 hs20 端点，hs20 对 hs8 预报提升及第三色均跨零。
- 复用 h0/8/14/20、逐层末位、arms、已封存预测及 split 补测。停止以同名高检索推断跨名绑定。下一步固定共同方向，交叉换物名前缀缓存和提问后缀，先扩充独立双部位行为资格，以同长度、同色错物和异名控制词形，提前预测接收者与部位方向交互、第三色夺位和同色损失。

## 246. P4687　固定部位操作与物名缓存交叉 [2026-12-27 04:11]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17526) · [报告](tests/gpt5/result/p4687/README.md) · [分段](tests/gpt5/result/p4687/map.png) · [秋葵](tests/gpt5/result/p4687/okra.png) · [异名](tests/gpt5/result/p4687/alias.png) · [预测](tests/gpt5/result/p4687/prediction.png) · [资格](tests/gpt5/result/p4687/coverage.png) · [本地清单](tests/gpt5/result/p4687/final.json)。跳过中心。串行 qt/q/gt/g/qs/gs，99 件 2770909062 字节，两次核验，最大重放误差 .000053。清理绘图缓存85845字节。AGENTS 对读无规则变化，客户端及 GLM5 未改。
- Qwen/GLM：原物固定 O=E+C 切换赢家复现 250/256、226/256。前缀 KV 对操作增量的影响 1.607/.699，末四位 H .234/.346。事后32格只换物名 1.513/.649，只换后续固定词 .430/.273。秋葵第636行只换 V 后 Qwen 白胜绿却输红。换名与等长同色错物比去两色后优势 .423/.202（24物），无物名词元交集18物 .305/.193。双模型异色两问均对9物；原名、异名、错物在同一问法全部合格的异色三元组仅秋葵第638/639行，不能认定自主绑定。
- 复用 qualified_names.csv、qualified_parts.csv、*_identity.json、*_atlas.csv、*_segments.csv、arms.npz 与 split.npz，具体部位另59异色组仅5组双问全过。主试受体数64/63，新问法 hs14 前缀交互仅 +1.17%/+.47% 均跨零，第三色31/94、34/92 不及模板40、35。下一步先扩同类、等长、无词形交集且两模型掌握的三元组，冻结物体族后预报有符号物名 V 写入、接收增益和十一色初始边界。停止原样扩相同交换格。

## 247. P4688　物名 V 写入、增益和十一色边界 [2026-12-27 04:28]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17579) · [报告](tests/gpt5/result/p4688/README.md) · [逐层写入](tests/gpt5/result/p4688/signed.png) · [增益](tests/gpt5/result/p4688/gain.png) · [预测](tests/gpt5/result/p4688/prediction.png) · [异名](tests/gpt5/result/p4688/identity.png) · [清单](tests/gpt5/result/p4688/final.json)。用户要求离线跳过中心，Qwen 后 GLM，108 件4052577476字节两次核验。统计重抽轴错误已纠正并用独立计数复核。清理字体缓存85845字节。AGENTS 对读，规则未变，未改客户端和 GLM5。
- 新问法96物192题。物名 V 均值不随之后的问题变化，末四位物名 V 清空改变赢家89/85题。四段局部增益之和相对全段误差 .51%/.52%，外推归零误差83%/75%。hs14 预报早两段 W 个体误差下降，但合计 W 仅 Qwen 稳定，G 两模型跨零。十一色初始边界去角色均值后改善10.44%/11.66%，原始赢家81/104，模板均103。严格异名对照9物16组81次错物对照，均外绿内白，无词元重叠仅5物，未过12物门。秋葵新问法第640/641行。
- 复用各阶段 values.npy、direct.npy、f0/4/8/14、arms、预测权重、qualified.csv、pairs.json、*_aliases.json 与 *_diagnostic.json。优先跨问法绝对边界校准与物体残差联合生成，分开核对首两名、真实翻转、误报及跨配色三元组。停止把个体连续误差改善当成赢家过门，勿重复切同样缓存格。

## 248. P4689　跨问法十一色边界校准、翻转和同色错物 [2026-12-27 04:47]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17631) · [报告](tests/gpt5/result/p4689/README.md) · [水煮蛋](tests/gpt5/result/p4689/case.png) · [分差](tests/gpt5/result/p4689/margin.png) · [翻转](tests/gpt5/result/p4689/flips.png) · [异名](tests/gpt5/result/p4689/identity.png) · [清单](tests/gpt5/result/p4689/final.json)。用户要求离线跳过中心。P4688 开发集复用，Qwen3-14B 后 GLM-4-9B，B14 前锁预测。87 件8731217214字节核验，绘图缓存清理85845字节。已对读 AGENTS，规则未变，未改客户端或 GLM5 台账。
- 185种38科植物两问分差较均值及未校准加个体项均改善，翻转未过。四个新物类64物，新问法2联合赢家32/128、37/128；翻转2/26、0/37，误报15/102、0/91，严格翻转均0。水煮蛋行256→260。事后用其余三类真实分数校准赢家71、52，只用其均值71、53，不能当盲测。异名严格39种7科、35白绿4黄绿，错物减真名距离+1.429/+0.445，GLM跨零；事后同属28种4科仅+0.082/−0.074，均跨零。
- 复用 q/g 的 forecast、weights、f0/8/14、arms，qualified、pairs、specificity、*_third 和 *_transfer。下轮按新类别/属留出，先做与目标无关的同域少样本校准对照和均值基线，分开预报初始十一色状态与换问增量，检验同属同配色、原赢家和第三色。停止用分差改进替代翻转命中、用异属相似替代身份。原场无需重采。

## 249. P4690　类别方向、同属同色差分及初始与增量预报 [2026-12-27 05:04]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17721) · [报告](tests/gpt5/result/p4690/README.md) · [轨迹](tests/gpt5/result/p4690/route.png) · [因果](tests/gpt5/result/p4690/causal.png) · [预报](tests/gpt5/result/p4690/prediction.png) · [鲜蛤](tests/gpt5/result/p4690/case.png) · [个体](tests/gpt5/result/p4690/individual.png) · [清单](tests/gpt5/result/p4690/final.json)。用户要求本地跳过中心，Qwen 后 GLM。P4689 植物原问缺 hs4，首次测试于锁预测前中止，恢复使用0/8/14，新物体四层均保留。清理重复1751862272字节和字体缓存85845字节。93件4607465256字节。AGENTS 对读，长期规则未变，未改客户端或 GLM5 台账。
- 八类各4参照12测试，hs0→14 类别读出70→90、75→84 /96。hs14 去类别方向超三组等幅乱序的净下降+0.055、+0.018，GLM跨零；hs8 符号相反。33个同类无重叠物子集两模型 hs14 均正，缺三类。联合预测初始未稳定胜直接核，问法2增量直接核更优。严格翻转2/35、10/48，给真实起点11/35、26/48。第三色夺位各13次，预测到事件1/0次。42对25属同色跨名输出差余弦0.424/0.097，事后扣词形0.299/−0.005，另一名称预测均输零。完全合格仅7对。
- 复用 q/g 的 forecast、arms、f0/4/8/14、last 与 pairs、*_route、*_account、*_spelling。先用互不共享物名词元、词长配平的独立材料及多组参照，检验共同方向特异性；优先预报初始十一色边界，增量保留无分组直接核。检验近邻、原前二外夺位及严格端点。停止用分类读出代替身份或原生路由，避免重切同一缓存。

## 250. P4691　无共享词片的类别关系、问尾救援与后续物名读取 [2026-12-27 05:22]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17832) · [报告](tests/gpt5/result/p4691/README.md) · [关系矩阵](tests/gpt5/result/p4691/map.png) · [轨迹](tests/gpt5/result/p4691/route.png) · [回补](tests/gpt5/result/p4691/rescue.png) · [重读](tests/gpt5/result/p4691/reread.png) · [预测](tests/gpt5/result/p4691/prediction.png) · [樱桃](tests/gpt5/result/p4691/case.png) · [清单](tests/gpt5/result/p4691/final.json)。本地跳过中心，113件811468878字节。主实验与补充各自 Qwen 后 GLM。补充第一次传参失败留 qm_failed，按 retry_lock 修复，使用 qm/gm。末位预览尾部未写完，现已按 done 后完整轨迹重算，勿用 *_curve_recheck 的原预览。清理字体缓存85845字节。AGENTS 已对读，长期规则未变，未改客户端和 GLM5 台账。
- 168 个物名在两分词器分别互斥，3×24 参照、96测试。hs14 末四位跨问类别 92、93/96，三组都对 70、74。事后无标签固定八簇 ARI .803/.709。去 C 对等幅乱序净下降 .0656/.0618，三组同号，但 GLM 第一组仅 .0013，材料类反例。换问同物 D 胜同类错物 .1184/.1218，等角仅 .0165/.0169，不能充作跨名身份。清问尾 C+D 保留赢家 91.1%/89.1%，只关 B14–39 末四位读物名 V 保留 44.3%/34.9%，联合保留 37.5%/25.2%。樱桃三组都读水果，单关 V 都从红改绿。联合预测十一色 MSE 优于直接核，首两名 MAE 未胜，赢家仍 35、32/96。严格翻转 0/13、1/19，前二外严格命中均零。
- 复用 q/g 的 f0/4/8/14、last、arms、forecast，qm/gm 的 cross 及 *_interaction、*_blind。优先固定 hs14，把后段置零诊断改为等幅同类同色、异色及非物名位置 V 的替换与恢复，交叉 C/D，分离内容匹配和整体扰动。另测无重叠别名，留出物体与问法，提前预测 55 个分差和干预变化。停止把类别读出、同名回补或平均误差代替身份和赢家预测。

## 251. P4692　物名 V 与问尾状态交叉、异名和新问法预测 [2026-12-27 05:36]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L17918) · [报告](tests/gpt5/result/p4692/README.md) · [樱桃](tests/gpt5/result/p4692/case.png) · [位置](tests/gpt5/result/p4692/transfer.png) · [救援](tests/gpt5/result/p4692/rescue.png) · [异名](tests/gpt5/result/p4692/alias.png) · [新物体](tests/gpt5/result/p4692/prediction.png) · [边界](tests/gpt5/result/p4692/boundary.png) · [清单](tests/gpt5/result/p4692/final.json)。本地跳过中心，82件931783674字节。Qwen 后 GLM 串行。清理字体缓存85845字节。AGENTS 对读，无长期规则变化，未动客户端、权重与 GLM5 台账。
- B14–39 末四位读取同类异色物名 V 等幅改变赢家 70/78、57/70，等幅非名 0、8。樱桃换芒果改黄，GLM 换梨白胜绿 .0492。删 D 后异色效应多 .192/.233，换问回补剩 .001/.032。新物272×2问，供受体原色不同跟随供体 346/425、323/427。事后对齐余弦 .939/.938，等长错配 .440/.440。供体领先>3 分时跟随 109/110、54/56。自然55项误差联合胜直接，但严格换 V 20/411、11/412，严格换问各1。无共享词片同属同花色166种，双模型两名都答对38种，真名优于错物的区间均跨零。
- 复用 qt/gt、q/g 各自 arms、f0/4/8/14、rec、新物 forecast、*_alignment、*_diagnostic 与 alias_score。下一轮同一供体轮换接收者并反向交叉，预报供体自然分差和接收者引起的偏移，冻结直接套用供体预报与差分核对照，控制实际注意力写入量。优先检验弱领先、第三色和严格两端。禁止把使用真实供体答案的诊断当提前预测。

## 252. P4693　多供体接收者交叉图谱、写入增益与低领先竞争 [2026-12-27 05:58]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L18004) · [报告](tests/gpt5/result/p4693/README.md) · [四物交叉](tests/gpt5/result/p4693/map.png) · [土壤](tests/gpt5/result/p4693/soil.png) · [配平](tests/gpt5/result/p4693/gain.png) · [结构](tests/gpt5/result/p4693/structure.png) · [第三色](tests/gpt5/result/p4693/weak.png) · [翻转](tests/gpt5/result/p4693/prediction.png) · [交互](tests/gpt5/result/p4693/residual.png) · [清单](tests/gpt5/result/p4693/final.json)。本地离线，跳过中心。Qwen3-14B 后 GLM-4-9B 串行。54件693683231字节，运行 tests/gpt5/p4693_audit.py 复核。清理两次字体缓存各85845字节。AGENTS 对读，长期规则未变，未动客户端、权重和 GLM5 台账。
- 新380名×2问，95个四物组，每模型2280条定向替换，首问1140边加五种对照。B14–39末四位实际写入等幅，物名跟随430/840、308/756，非名92、71，供体自身QK 433、329。动态优于冻结，接收者自身QK优势未过。供体低领先≤1时第三色199/743、207/797，高领先>3时20/314、7/127。苔藓读土壤均棕，第二问只有Qwen是第三色。进入B14前锁定的低组翻转严格命中40/559、41/628，第三色事件检出9、12，误报43、39，三色全对均零。事后两端给真分升到317、327，真实两端直接套供体已有316、330。总ε小胜，扣行列效应后纯交互方向余弦均跨零。不可解释为身份绑定或精确编辑。
- 复用 q/g 内 f0/4/8/14、arms、writes、forecast 和 *_effects、*_limits、*_residual。现有组作发现，先用无对角线的两接收者×两供体四格差消去主效应，预报挑战色相对赢家的有符号变化。固定 V 差及写入量，分离直接投影与后续敏感度，另留新四物组新问法，同时考核自然排名、严格翻转、第三色误报。停加只降低平均误差的核项。

## 253. P4694　双接收者、双供体四格与分段继续计算 [2026-12-27 06:16]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L18090) · [报告](tests/gpt5/result/p4694/README.md) · [泥浆与池塘](tests/gpt5/result/p4694/case.png) · [分段恢复](tests/gpt5/result/p4694/cut.png) · [逐层](tests/gpt5/result/p4694/layers.png) · [方向和响应](tests/gpt5/result/p4694/factor.png) · [预报](tests/gpt5/result/p4694/prediction.png) · [低领先](tests/gpt5/result/p4694/weak.png) · [清单](tests/gpt5/result/p4694/final.json)。本地离线，跳过中心，56件879481601字节。Qwen3-14B 后 GLM-4-9B 串行，tests/gpt5/p4694_audit.py 只读核对。清理字体缓存85845字节。AGENTS 已对读，规则未变，未动客户端、权重和 GLM5 台账。
- P4693 训练，另118组472名×两问。每模型2832边1416四格。B14起替换到B25恢复4.1%、53.4%，到B31恢复87.8%、90.3%，到B35恢复99.2%、99.3%。冻结直接增量首问恢复80.7%、84.0%。配平互换方向后，响应与方向在动态四格上的投影分别 .473/.207、.318/.313，GLM 差跨零。新组四格换问余弦 .366/.265，颜色交互式提前预测 .004/.006 跨零，双差核 .056/.029 微正但幅度太小。低领先严格翻转54/861、50/928，套供体65、70，第三色检出28、7，误报75、37。事后扣掉拟合交互仅改变97/347、63/293个真实第三色。不能把第三色直接当交互。
- 复用 q/g 的 layers、arms、forecast 与 *_mechanism、*_boundary、*_robust、*_inverse。下一轮以 B20–25 与 B26–31 互为对照，独开、联合、反向关闭和回补，分离窗口必要性与累计恢复。固定相同中点与写入，正负小步测响应增益和非线性偏离。另锁自然初始排名及加性终点，交互须带来严格翻转和第三色净收益。停止仅凭总误差追加核项。

## 254. P4695　新增 Llama-3.1-8B 基础版与三模型串行入口 [2026-12-27 06:30]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L18170) · [来源和恢复](tests/gpt5/result/p4695/README.md) · [离线校验](tests/gpt5/result/p4695/audit.json) · [三模型入口](tests/gpt5/research_models.py)。models/hf/Llama-3.1-8B 已安装。13 件共 16,069,770,769 字节，4 个权重分片与 Meta 发布摘要一致，291 个 BF16 张量、分词器及索引离线核验通过。分词器中断后已补齐，未执行 GPU 前向。
- 依 AGENTS §7.1，新实验使用 research_models.MODELS 和 run_serial，先 qwen，再 glm，最后 llama。Llama 仅 B0–31，先校准候选色词、无操作复现和功能窗口，勿沿用双模型脚本的 40 层循环或 B35 截断。历史冻结材料不改。P4694 的科学问题继续保留。

## 255. P4696　同方向写入的接收者差异、窗口交叉与初始排名瓶颈 [2026-12-27 06:59]

- [GPT5 台账](research/gpt5/docs/AGI_GPT5_MEMO.md#L18185) · [报告与六图入口](tests/gpt5/result/p4696/README.md) · [窗口](tests/gpt5/result/p4696/window.png) · [误差诊断](tests/gpt5/result/p4696/diagnostic.png) · [封存](tests/gpt5/result/p4696/final.json) · [只读复算](tests/gpt5/p4696_audit.py)。用户所称 P4695 实验续 P4694，P4695 号已用于设备部署。按 AGENTS §7.1 顺序运行，跳过中心，不改客户端。86 件本地校验，保留端点。C 盘已恢复，原计算未丢失。q/、g/、aligned/l/ 为三模型主结果，Llama 根目录 l/ 和 llama_analysis.json 误用了旧问法，仅作对照。补测问法已逐字对齐，物体相同，不计独立复现。
- 113 个四物组、452 个名称、两新问，三模型各 2,712 个 V 替换，按整组估计区间。A=B20–25、B=B26–31。Qwen/GLM/Llama 单开 A 恢复 6.42/65.51/54.89%，单开 B 62.59/25.78/4.37%，AB 80.73/90.46/57.75%。首问定向回补均胜关闭和等幅错配。Llama 仅 32 层，关 B 仍保留 97.49%。同一中点与方向下，±1/16 估斜率和曲率外推 ±1/2，AB 二阶恢复 97.18/96.58/99.97%。仅为同接收者局部计算，幅度和计算深度未配平。
- 三模型严格翻转和第三色均未过门。低领先命中 60/530、119/761、129/980。事后仅知真实交互为 69/135/129，换入实测加性主效应为 199/291/344，同时知初始赢家为 419/602/819。不可将代入真值算作预测。下一步在新类别和新问法先预测自然 55 分差和干预后接收者、供体主效应，锁定交互模型，分项检验低领先误报及严格翻转，按等范数及剩余深度对齐窗口。未胜供体前暂停提高交互秩和细分头。尚未证明跨名称身份、事实容量或持久修改。
