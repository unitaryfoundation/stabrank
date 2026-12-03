# 用三次 Pauli 测量核对六比特分支的五项假设

令 (T) 是指定两个八比特测量结果得到的六逻辑比特向量。假设 (T=\sum_{i=1}^m c_i s_i)，其中 (m\le5)，每个系数非零，且所得表示极小。在初始字典中删去满足以下条件的射线。若一个双 Pauli 检验的四比特像具有稳定子秩至少五，其拒绝的每条六比特射线都不能出现在分解中，因为只要一项消失就至多留下四项。具体地说，一个射线被拒绝恰当且仅当它的带符号稳定子群含有该二生成元测量群某个非恒等元素的反号。每批这样的四比特认证测量来自 `quick-six-o<ID>-batch-*.npz`，其所用四比特到三比特原证据和收尾张成检验见 `../code/quick_six_lower.py`。冻结的 8,192 项布尔表按原两检验及其保态对称扩张重建，并逐标签核对。对这些有符号标签置换，还检验其保留所有目标 Pauli 期望，以及它保乘积或保经复共轭的乘积，因而诱导目标的 Clifford 或反幺正 Clifford 对称。

在去掉初始禁用签名后，所有纯稳定子射线都对应一个六维带符号极大交换群。对十二个二元 Pauli 坐标的子空间按唯一约化行阶梯形枚举，每个基向量两个符号均造，遇到反对易或生成禁用元素即退出。由二元行阶梯形式的唯一性，每张剩余射线表完全，且单射。

取三个独立、两两交换的带符号检验 (p,q,r)。若其三比特像 (T_{pqr}) 的秩至少四，分解的 (m) 项中至多一项可被其联合投影杀掉。设 (G=\langle p,q,r\rangle)，则两条六比特射线 (s,t) 如各有一个稳定子分别属于 ( -(G\setminus\{I\}))，就不能同时出现。可按此删除两条射线之间的边。所有计算均用 (P(x,z)=i^{|x\wedge z|}X^xZ^z)，符号置于第 (2n) 位。对某个稳定子将哪个测量结果视为拒绝由上述反号关系唯一决定。

投影到三逻辑比特时，在八个群元素的 X 位移所张子空间的每个陪集中取数值最小的生成基点，并满足所有对角约束。在三检验情形，八条码基矢各由群平均得到，原向量在这八条基矢上的未归一化振幅是高斯整数。该最小代表顺序给出仿射二元编码，因为位移子空间的主元统一取零；其余位由对角检验施加仿射线性条件。各支撑上的 Pauli 相位来自交换群作用，故解码为稳定子等距映射。代码用已有的三比特有限域检验在 (\mathbf F_{65537}) 中给出秩四下界。独立回放改用 (\mathbf F_{257})、完整三比特仿射字典及逐首锚商空间的割线检查。至多三条稳定子列有一个非零小阶子式，其高斯范数不超过 (3^3)；复数三项分解一定在两种模约化中给出相应的有限域分解。

极小表示的各条射线不同，全部必须组成剩余图中的团。枚举每个极大团，同时对每个极大团用 (\mathbf F_{12289}) 的独立消元检查能否张成目标，取 (i\mapsto1479)。若一个所求至多五项的复数分解存在，归一化后的稳定子列有一个非零小阶子式，其平方模不超过 (5^5=3125<12289)。该分解一定保留在模域中，即使所在的整团有更多射线。只要没有极大团的有限域张成包含目标，便得出无条件五项排除。搜索过程中随机性仅影响发现哪些可用三检验，保存的带符号代表逐一可检验，未能排除的边全部保留。

~~~sh
O=research/problems/cs4-eight
clang++ -O3 -std=c++17 -I "$O/code" "$O/out/review-projection-six-pair-filter.cpp" -o scratch/cs4-review-six-pair-filter-sym
clang++ -O3 -std=c++17 -I "$O/code" "$O/out/review-projection-six-pair-filter.cpp" -o scratch/cs4-review-six-pair-filter
clang++ -O3 -std=c++17 "$O/out/review-projection-rref-list.cpp" -o scratch/cs4-review-rref-list
.venv/bin/python "$O/out/review-projection-six-pair-filter.py" 914 --trials 9 --symmetry
.venv/bin/python "$O/out/review-projection-six-pair-filter.py" 914 --audit-witnesses
.venv/bin/python "$O/out/review-projection-six-pair-controls.py"
~~~

每类使用的随机种子、每对最多尝试次数、源单禁批次、冻结表哈希、初始 RREF 字典数量、见证检查数及剩余图记录在 `review-projection-six-pair-o<ID>.json`。带对称选项时仅记录三检验轨道代表。第二次回放用实际有符号置换再次扩张，再用独立的数据结构重构图。`review-projection-six-pair-controls.json` 记录含任意多相复系数的三个植入实例，所有原项间的边均予保留。
