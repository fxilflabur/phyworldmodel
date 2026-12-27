Physon · FT8 / FT9 / FT10 可运行研究包

解压后进入 physon-parallel。在已安装 Python 3.10+、NumPy、PyTorch 和 Pillow 的环境执行下列命令。读取视频还需要 OpenCV 或同时提供 ffmpeg 与 ffprobe。默认 CPU，单例无需 GPU。共享 GPU 必须通过项目授权租约运行。不要使用 python -O。原始训练分片不在包内。

python -B suite.py --check
python -B suite.py --stage ft8 --policy HR --output original.npz
python -B suite.py --stage ft8 --policy ENERGY --output corrected.npz
python -B suite.py --stage ft9 --mode S --output single.npz
python -B suite.py --stage ft9 --mode V --output clip.npz
python -B suite.py --stage ft9 --mode D --output range.npz
python -B suite.py --stage ft9 --mode VD --video sample/camera.mkv --output rgbd.npz
python -B suite.py --stage ft9 --mode VD --policy ENERGY --output combined.npz
python -B suite.py --stage ft10 --body multi --output impact.npz

实验选项用于研究。判断是否达到推荐标准请查实验报告。--seed 的取值为 101 至 108。--device cuda 使用已有 GPU 环境，--fast 仅适用于 FT7 已验证的 64 例批量、RTX 5090 和其指定的 CUDA 与 Triton 栈。不要通过重复单条输入冒充 64 例。

FT8 使用与冻结 FT7 相同的坐标和连接观测格式，见 frozen/README.txt。未被证实的疑似失效键可以降低支撑，观测带来反证时允许解除。已经物理断裂或直接确认断裂的边不可复活。HR、HOLD、REVISE、ENERGY 和 OPEN 分别是原模型、保留疑似、允许纠错、纠错加能量校准和无新增观测对照。work 和 work_labels 一一对应，记录离散功、估计修正、释放和误差。first 的单位是 0.03 子步，257 表示截至末帧未断。confidence_history 保存潜在漏断概率，数值越高表示连接越可疑。

FT9 的 --input 指向 start.npz，只有网格初始位置历史 x、截至第 32 帧的 first、外载 A、rate、ramp。--images 指向每包 rgb_T.png 和 depth_T.png 所在目录，也可用 --video 替代 RGB 文件。需要按 32、36、40、44、48 帧顺序提供五幅图像，每幅 512×512，整型深度以每单位 1024 缩放。RGB 与深度必须注册到同一像素网格，投影为 (255.5 + 11 x, 255.5 + 10.56 y)，背景深度为 52 + 0.28 y。S/V 不使用深度，D 不使用 RGB，VD 同时使用两种观测，A 是不学习的像素质心对照。文件入口按单例运行，程序接口 Suite.track 支持 B×5×512×512×3 的 uint8 图像与 B×5×512×512 的整型深度。可用 Suite.start 和 Suite.frame 按时点送入图像，再用 Suite.finish 完成剩余推演。传入的必须是与样例匹配的标定物体图像，不支持任意自然视频、无人提供初始点阵或未知相机。

FT10 的 --input 指向 volume.npz，x 与 v 为 B×186×3 初始位置与速度，mass 为 B×186 正质量，category 为 B×186 的 0/1 材料标记，materials 为 B×2×2 的可见描述符。节点顺序对应 6×5×5 靶体和 3×4×3 撞击体的数组行主序，初始单位格距与本例相同。输出位置含初始在内共 41 帧，步长 0.01，每 4 步一帧。first 和 hit 用物理子步编号，161 表示未发生，axis_a / axis_b 是结构边端点。contact 最后一维分别是瞬时重叠对数、法向力标量之和和最大重叠。multi 是学习到的两种材料模型，homogeneous、ghost、uncut 是均质、无接触、无结构断裂对照。只包含两个物体之间的无摩擦软接触。

两个二维方向共用 FT7 主干，三维模型独立训练。当前没有直接把自然视频还原为三维物体或真实材料参数的能力。示例均为合成场景，不代表测试集平均值。
