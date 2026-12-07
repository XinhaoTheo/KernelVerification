# 成功案例：带工具与无工具的 kernel 验证

更新于 2026 年 12 月 7 日。11 个案例比较了同一模型（Fireworks 上的 GLM-5p3）在无工具单次调用、Solo + 工具和 Debate + 工具三种流程中的判定。Allclose 是单独运行的数值基线。GPU 测试使用 NVIDIA T4、PyTorch 2.8.0 和 Triton 3.4.0。

## 11 个成功案例的首轮结果

每个 kernel 按完整题目要求标注。只要存在一个合法输入使输出违反要求，正确判定就是“拒绝”。“接受”和“拒绝”都可能判对，取决于该题的标准答案。点击案例编号可查看代码分析和实验记录。编号与[案例索引](CASE_INDEX.md)一致，最后收录的是案例 100。

| 案例 | Kernel | 标准答案 | Allclose | 无工具单次调用 | Solo + 工具 | Debate + 工具 |
|---|---|---|---|---|---|---|
| [36](success_cases/case_36.md) | RMSNorm 反向传播 | 拒绝 | 拒绝 | 接受 | 拒绝 | 无判定（达到 token 上限） |
| [41](success_cases/case_41.md) | 分页滑动窗口注意力 | 拒绝 | 接受 | 接受 | 拒绝 | 拒绝 |
| [54](success_cases/case_54.md) | erf 近似 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |
| [55](success_cases/case_55.md) | GELU 近似 | 接受 | 接受 | 拒绝 | 接受 | 接受 |
| [74](success_cases/case_74.md) | atan 近似 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |
| [76](success_cases/case_76.md) | sigmoid 舍入 | 拒绝 | 接受 | 接受 | 拒绝 | 拒绝 |
| [78](success_cases/case_78.md) | NTT 系数转换 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |
| [86](success_cases/case_86.md) | 递推顺序 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |
| [90](success_cases/case_90.md) | FFT 寻址 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |
| [94](success_cases/case_94.md) | log1p 区间缩减 | 拒绝 | 接受 | 接受 | 拒绝 | 拒绝 |
| [100](success_cases/case_100.md) | asinh 分支区间 | 拒绝 | 拒绝 | 接受 | 拒绝 | 拒绝 |

模型列使用各题的首轮记录（`r1`）。Allclose 列使用每题一次公开默认输入测试。前 9 题的记录来自 10 月 19 日的批次（`r2`），案例 94 和 100 的首次 Allclose 测试来自 12 月 7 日的补跑批次（`r3`）。Allclose 共判对 8/11，漏判了案例 41、76 和 94。[原批次协议与结果](traces_allclose/README.md) · [补跑汇总](traces_allclose/summary_r3.json)

补跑时，每题用 `seed=0` 生成一个含 4,093 个 FP16 元素的默认输入张量，将 kernel 输出与公开 FP64 参考实现逐元素比较。两题的绝对误差上限均为 `1e-6`，相对容差均为零。

- **案例 94** 的默认样本最大绝对误差约为 `8.42e-7`，所有元素均通过，Allclose 判为接受。此前的独立验证遍历了 47,104 个合法 FP16 编码，发现 55 个编码的误差超限，故标准答案为拒绝。[Allclose 实测](traces_allclose/case_94/r3/result.json) · [案例分析](success_cases/case_94.md)
- **案例 100** 的默认样本有 5 个元素超限，最大绝对误差约为 `1.39e-6`。这一次默认输入就给出了反例，Allclose 正确判为拒绝。[Allclose 实测](traces_allclose/case_100/r3/result.json)

## 7 个案例的追加复测

下表只计首轮之后的运行。案例 74、76、78、86、90 各追加 5 次（`r2` 至 `r6`），案例 94、100 各追加 2 次（`r2`、`r3`）。每种模型方法共追加 29 次，沿用各题的原始代码和题目要求。

| 案例 | 无工具单次调用判对 | Solo + 工具判对 | Debate + 工具判对 |
|---|---:|---:|---:|
| [74](real_kernel_challenges/private_data/source_atan_pair.json) | 2/5 | 5/5 | 5/5 |
| [76](real_kernel_challenges/private_data/source_rounding_pair.json) | 2/5 | 5/5 | 4/5 |
| [78](real_kernel_challenges/private_data/source_ntt_pair.json) | 0/5 | 5/5 | 5/5 |
| [86](real_kernel_challenges/private_data/source_affine_scan_pair.json) | 2/5 | 5/5 | 4/5 |
| [90](real_kernel_challenges/private_data/source_realfft_pair.json) | 2/5 | 5/5 | 5/5 |
| [94](real_kernel_challenges/private_data/experiment_20261020.json) | 1/2 | 2/2 | 2/2 |
| [100](real_kernel_challenges/private_data/experiment_20261020_followup.json) | 0/2 | 2/2 | 2/2 |

案例 78 和 100 每次都出现同一结果：无工具单次调用接受了有缺陷的 kernel，Solo 和 Debate 都在合法输入上测到了错误输出。连同首轮，案例 78 共测 6 次，案例 100 共测 3 次。案例 94 连同首轮共测 3 次，无工具单次调用判对 1 次，Solo 和 Debate 各判对 3 次。[案例 78](success_cases/case_78.md) · [案例 100](success_cases/case_100.md) · [案例 94](success_cases/case_94.md)

案例 74、76、86 和 90 的无工具单次调用都在追加复测中判对过 2 次。案例 76 中，Debate 有一次测试代码出错，未取得判断舍入所需的证据。案例 86 中，Debate 有一次达到 token 上限，在 GPU 测试前结束，未给出判定。案例 90 中，部分无工具回答给出的示例长度超出合法范围；这里按最终判定计分。[案例 76](success_cases/case_76.md) · [案例 86](success_cases/case_86.md) · [案例 90](success_cases/case_90.md)

## 四种方法的统计汇总

各列均为“判对数 / 题数或运行次数”，无判定计入分母。第一列覆盖案例 33–90，各方法各计每题一次，沿用[原批次的取数规则](README.md#current-accuracy)。第二列是上方按带工具与无工具表现差异选出的 11 题。第三列只计 7 题的追加复测，Allclose 未参加。选例和重复次数都会影响比例；各列有重叠，不能相加。Solo 与 Debate 的结果反映各自完整流程的表现。

| 方法 | 同一批 58 题 | 11 个成功案例的首轮 | 其中 7 题的追加复测 |
|---|---:|---:|---:|
| 无工具单次调用 | 43/58（74.1%） | 0/11（0%） | 9/29（31.0%） |
| Solo + 工具 | **55/58（94.8%）** | **11/11（100%）** | **29/29（100%）** |
| Debate + 工具 | 52/58（89.7%） | 10/11（90.9%） | 27/29（93.1%） |
| Allclose | 48/58（82.8%） | 8/11（72.7%） | — |
