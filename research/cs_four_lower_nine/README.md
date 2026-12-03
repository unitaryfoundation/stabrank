# 修订版全量重放

`full`、`diagonal` 和平台默认的 `attested` 都先从七比特物理目标和有符号测量组重建两套直接叶。组号和输入表是待判定的对象。两次 C++ 筛选写入空目录，只把本次判定成功的测量组交给约束图。历史 JSONL 只供事后对照。直接叶没有恢复模式。出现未知判定、命中、容量不足、行遗漏或子进程失败会中止验证。

测量组分别为 1,651 和 1,264。预期两套分别需要 1,572 及 1,190 次非空库四列末端，另有 79 和 74 次空库排除。完整程序记录实测次数、组与目标哈希、源码、执行文件、筛选参数及决定文件哈希。273 个登记批次含 224 个四比特来源批次和 49 个首项批次，与上述 2,915 个直接叶为两项不同义务。`full` 现场判定全部 273 批；`attested` 现场抽取登记批次中的 6 批，核对其余 267 批的证书，并重跑 DD、局部、横向及前置下界等依赖。两种模式都要求直接叶全数新判。第二末端程序在原物理坐标以另一素数独立实现伙伴搜寻，仍共享已验证的物理来源。

证书命令（从含有 bounds 的解压根目录执行，使用可写的全新目录）：
~~~sh
python3 verify_challenge/stabrank_verify.py bounds/CS-m4-upper-9.json
python3 research/cs_four_lower_nine/verify_nine.py --mode full --leaf-jobs 5 --work full-work --receipt full.json
python3 research/cs_four_lower_nine/verify_nine.py --mode independent --work alternate-work --receipt alternate.json
python3 verify_challenge/stabrank_verify.py bounds/CS-m4-lower-9.json
~~~
`--leaf-jobs` 仅改变 224 个四比特登记批次的调度，默认值为一。各进程从空的临时目录启动，批号的同余类不相交。若需单独补算，使用 `leaf_batches.py --ids ... --receipts 新空目录` 并保留原日志和输入版本。本程序不会凭已有回执跳过计算。

# 四份受控 S 态的精确稳定子秩

取 \(v=(1,1,1,i)^T/2\)，相邻两比特为一份。本证书证明 \(\chi(v^{\otimes4})=9\)。下界覆盖全部八比特纯稳定子射线和任意复系数。九项上界由两份 CS 的三项分解取张量积得到，程序独立检查原态的 256 个坐标。计算和审计的范围见证明正文。

## 从压缩包运行

将整包解压到本地空目录，进入含有 `bounds/` 与 `verify_challenge/` 的目录。使用 Python 3.11 及以上、NumPy、SymPy 和支持 C++17 的编译器。格式检查另需 jsonschema。本地完整复算使用 CPython 3.12.13、NumPy 2.5.5、SymPy 1.14.0 和 arm64 上的 Apple Clang 21。保持 Python 及 C++ 的断言开启。程序只在本地计算。

~~~sh
python3 verify_challenge/stabrank_verify.py bounds/CS-m4-lower-9.json
~~~

该命令运行固定版本的上游验证器。证书预算为 3,600 秒，申请档位为 `attested`。每次会核对 273 个批次文件的 SHA-256、分区边界、输出长度和参与的原始振幅。随机种子固定为 20261202，按层重算 4 个三/四副本首项批次和 2 个四比特投影批次。三份 CS 前提、七项排除、双副本纯对角全部 2,549 个前缀、930 个复数命中、48 个末端格、物理双测量分类及其余各证明接口均在该命令中另行验证。本修订的三种主模式还从物理输入新判 2,915 个直接叶，仅将本次新判成功的组交给后续搜索。其余登记批次可用下列全量命令重新运行。

~~~sh
python3 research/cs_four_lower_nine/verify_nine.py --mode full --receipt full-replay.json
python3 research/cs_four_lower_nine/verify_nine.py --mode independent --receipt independent-endpoints.json
~~~

`full` 在同一次运行中从物理振幅重作 111,353 个四比特投影记录和 3,062 个三/四副本纯对角首项，另重跑默认入口的全部依赖。总耗时会超过平台单次预算。第二条命令用物理计算基超平面、不同的稳定子枚举与素数 786433 独立复算三、四副本纯对角末端。每次可加 `--work <空目录>` 保留具体计算数据。分片复算命令和断点见下文。

## 完整证明和可单独运行的部分

本包的机器可读文件保持原项目相对目录。以下命令解出所有已校验的源码、物理投影、关键数据和逐步证明。在新生成的 `evidence/research/problems/cs4-eight/out/` 下阅读 `exact-nine-proof.md` 和 `global-logic-audit.md`，正文链接指向同一目录树内的推导或运行记录。

~~~sh
python3 research/cs_four_lower_nine/verify_nine.py --mode extract --work evidence
python3 evidence/research/problems/cs4-eight/code/exact_nine_controls.py \
  --certificate research/cs_four_lower_nine --output controls-replay.json
~~~

| 计算 | 独立入口或证明 |
|---|---|
| \(\chi(v^{\otimes3})=6\) 与四份七项排除 | 证书旁 `prerequisite/verify_challenge/cert_cs_four_lower_eight.py`。三副本部分内嵌自既有精确证书 |
| 无共享的 Gram 矛盾 | 解出目录的 `out/anchor-disjoint-eight.md`，精确上下界 36,864 和 36,704 |
| 所有物理双测量 | `release_candidate/two-check/verify_two.py --mode full`。1,189 个轨道，1,431,320,040 个高秩码和 226,500 个例外 |
| 单副本、双横向、混合与全横向分支 | 解出目录中 `release_candidate/local`、`transverse`、`sectors` 的说明，及证书旁 `sector_sources.py` |
| 两副本纯对角共享 | 证书旁 `dd/verify.py --mode full --work <空目录>`。证人也用整数消元在高斯有理数上重算 |
| 三、四副本纯对角共享 | `verify_nine.py --mode diagonal` 全部首项及物理投影，`--mode independent` 另用原生物理坐标和不同素数复核 |
| 四比特高秩来源 | 224 个批次，13 个父测量步骤。个别步骤重用同一物理输出，因此 111,353 指有序步骤内的记录总数 |

在保留的空目录中可以单独重算耗时最长的四比特层。下面的命令重算编号除以 5 余 0 的批次，即 0、5、10 等。把 `--shard 0 5` 的第一个数依次改为 1、2、3、4，就覆盖其余批次。只选择尚待计算的批号并使用新的空回执目录。

~~~sh
python3 research/cs_four_lower_nine/leaf_batches.py \
  --root evidence/research/problems/cs4-eight \
  --stored research/cs_four_lower_nine/diagonal/batches \
  --shard 0 5 --receipts four-receipts
~~~

## 证据范围

原始研究、独立计算实现以及项目内逻辑核查均在本地完成。未使用 Lean 将本数学命题全形式化。上游程序的 `attested` 输出对不在单次预算内重跑的批次采用摘要和确定性抽查，逐批独立回放另有本地记录。模型参与了推导、程序编写和独立实现。外部同行评议与榜单接收另行记录。此前公开的四副本记录为五至九。[Unitary Foundation 的 CS 榜单](https://unitaryfoundation.github.io/stabrank/orbits/CS.html)
