# FT24R · 从探测图到持续动作的离线运行

将本轮私有归档中的 `ft24/FT24-stable.zip` 解压，进入 `FT24`。如需在第 80 步换细网格，把同一归档下的 `ft25/FT25-offline.zip` 解到同一父目录，得到并列的 `FT24` 和 `FT25`。运行包包含模型及上一轮依赖，不需要联网或设置实验目录。验证环境为 Python 3.10.12、NumPy 2.2.6 和 PyTorch 2.14.1，命令均使用 CPU。建议将 OMP_NUM_THREADS 与 MKL_NUM_THREADS 设置为 2，避免把微小矩阵拆给过多线程。保留 Python 断言。输出文件须使用新名字。

## 先核对权重与输入

~~~sh
python -I -B ft24.py --check
python -B test_sums24.py --torch
python -I -B ft24.py --test
~~~

`--check` 按清单逐文件检查并核对两次冻结摘要。`--test` 从图像出发，在材料表和可见编号都反转的情况下复算，再把第 80 步的存档反转后继续推演，同时检查首断、传力相关记录、两次外载、状态被改写和内核标签被泄露。测试不读取演示真值。

## 保持原网格

~~~sh
python -I -B ft24.py --sample long --task predict --out all.npz
python -I -B ft24.py --sample long --task save --out t80.npz
python -I -B ft24.py --task resume --input t80.npz --out continuation.npz
python -I -B ft24.py --task exchange --input t80.npz --out renamed.npz
~~~

- `base`、`tie`、`trio`、`long`、`five` 为二至五材料。另有同物性重名和停用槽的 `aliases`，以及没有图像证据的 `blank`。默认 FT24R 的 `refined` 模式，种子 101。用 `--method set` 运行 FT24，`--method control` 运行等容量对照，`--method slot` 运行有材料编号编码的对照。种子 101–108。CLI 不用真实世界名称或材料排序。
- 交付包默认使用两段式材料求和与 CPU 末维对齐。加 `--original-sum` 可恢复首轮的求和实现，再加 `--original-layout` 可取消对齐。重现完整计分仍需同一设备、同一批量、冻结程序、权重和评估数据。独立 CPU 复算可能改变极少数断裂事件，跨设备比较应先区分从像素重新反演与从已有物理状态恢复。
- 输出为 NumPy NPZ，使用 `np.load(path, allow_pickle=False)`。`x` 和 `v` 维度为批量、帧、物元、三维坐标。`step` 给出实际时刻，完整推演为 0 到 160 每 4 步，恢复为 84 到 160。碰撞后第 80 步存档发生在第一次外载之前，完整轨迹中第 80 步的速度已经施加该动作。位置不跳变。
- `first` 的 0 表示初始缺键，1–160 为首次断裂时刻，161 表示截至终点仍然存活。`energy` 表示动能，不含弹性与接触储能。`jump_step` 为 80、112。`jumps` 每次给出线动量增量模、角动量增量模和动能增量。全部为合成量纲。
- `posterior` 对去重物理类，`external` 对用户给定的表行。`classes` 给出对应关系。完全相同的活跃描述符按一个物理类归并，对外均分。仅硬度相等的材料仍然区分。未知类别不得假定为 0。

## 从图像进入 FT25M

~~~sh
python -I -B ft24.py --task save --sample trio --ft25 ../FT25 --history past.npz --out state.npz
python -B ../FT25/portable_m.py --state state.npz --history past.npz --output loaded.npz
python -B ../FT25/portable_m.py --state state.npz --history past.npz --free --output free.npz
~~~

使用 101–104 任一成对种子。前一条命令只计算到第 80 步，同时写出第 8 到 72 步每八步的九个历史时刻，绑定当前存档和指定 FT25M 的权重摘要。未来动作在最后两条命令才进入。两次预测均从同一细分状态出发。单独的原始 FT24 存档缺少这九个时刻。不能用别的试件的历史替代。FT25M 的原始训练使用 set 后验，FT24R 后验属于后续迁移检查。

## 自定义同规格试件

将 `--sample long` 替换成 `--input my_public.npz`。先复制并检查 inputs 中的公开样例。shape 为三维网格尺寸，B 是批量，N 包含撞击体，K 是目录行数。仅接受下列字段。

| 字段 | 形状与类型 |
|---|---|
| shape，active | [3] int64，[B,K] bool |
| x，v，mass | [B,N,3]、[B,N,3]、[B,N] float32，质量为 1.18 |
| materials，shell | [B,K,2] float32 归一化硬度及韧性，[B,N] int64，内核必须填 −1 |
| 各 t_rgb | [3B,3,192,192,3] uint8 |
| 各 t_depth | [3B,3,192,192] int32 |

t 使用 20、44、68、96。三轴探测与摄像机标定须与实验一致。同批使用同一几何和相同的有效物理类数量。不能直接把普通单目照片、现实材料手册、隐藏标签或未来帧传入。按已验收范围使用，不能由代码接受更长的表就推断精度。
