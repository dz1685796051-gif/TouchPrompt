# TouchPrompt V3.0：肩部稀疏接触仿真（单种子）

**结论：完整 Prompt 在未输入的同肩端点上比同预算无触觉学习先验好 0.82 mm，但没有证明 UV 的独立优势，也没有胜过外部三维残差头。** 这是合成 MHR 坐姿的开发验证，不是真机、真人、穴位标定或独立测试集成绩。

研究基线 `f7c1e90cb71e`，接口审阅基线 `b36a6ba4f360`。种子 `7201`，100 个训练身份、20 个独立开发身份，共 12,000 帧。五个方法均完成 300、1000、3000、6000 步四档快照；每档覆盖全部 2,000 个开发帧。未追加种子。

## 6000 步：未输入端的绝对三维误差

|方法|误差（mm，越低越好）|
|---|---:|
|RGB-D 初始预测|38.93|
|无触觉学习先验|19.13|
|去除 UV 的同预算模型|18.54|
|完整 Touch Prompt|18.31|
|不做历史运动补偿|18.18|
|外部三维残差头|17.37|

先按身份平均；增益定义为对照误差减正确输入误差。完整 Prompt 对学习先验：+0.820 mm，身份级配对 bootstrap 95% 区间 [0.572, 1.069]；对无 UV：+0.229 mm，区间 [−0.214, 0.682]。正确对打乱触觉：+0.047 mm，区间 [0.032, 0.063]；严格互换没有满足同图、同历史、同命令的对子，记为 N/A。外部残差头在本项优于完整模型，不据此声称它在全部几何指标上最好。

开发集共 1,600 条独立预发命令，命中 1,357 条；重复条件不是独立命令，主表未删除未命中。正确输入评分包含 16,000 个条件行。真值运动只进几何诊断。注册深度缩放和前景筛选复用了生产数学路径，但渲染、遮挡和框是仿真或代理，未验证生产感知引擎的端到端等价性。

## 发布文件

- `results/snapshot_curve.csv`：各方法的快照损失、验证误差、梯度、残差和主要对照；`results/training_curves/`：五条逐步曲线，已去掉逐帧来源。无有效观测时不更新是既定回退，不应把单个零梯度当作整个训练失败。
- `results/step_6000/main.csv`、`evaluation.csv`：最终主表和四点、局部 PVE、法向等分项；`paired_advantage.csv`：配对增益与置信区间。另三档目录结构相同。`conditions.csv` 区分静态、刚体、局部耸肩、噪声、遮挡和污染排除。
- `results/split.json`、`pair_contract.json`：隔离与配对审计。`single_touch.csv` 和 `model_information.json` 用于区分“网络使用 UV”和“UV 改善了主指标”。
- `scripts/`：本次研究的拓扑检查、合成数据、感知基线复核、触觉模拟、几何拟合、解码器训练、评估与 GPU 分片验证实现。仅发布夹在授权组件之间的研究代码；不分发第三方实现、权重、网格、相机图像、身份级记录、检查点或缓存。

## 运行边界

无需模型的几何检查：在 `scripts/protocol/` 运行 `python3 -B -m unittest -v test_geometry`（需要 NumPy）。发布表可以独立读取；全量精度复现需要另行准备有权访问的资源，不能仅靠本仓库从零运行。

授权环境：原运行使用 PyTorch 2.5.1+cu118、RTX 3060 12 GiB、SAM 3D Body DINOv3 和 MHR；还需要 NumPy、SciPy、OpenCV、Pillow、trimesh、匹配的研究 overlay、仿真 shape/pose 输入与静态相机标定。`TOUCHPROMPT_DATA_ROOT` 指向保持原研究输入布局的目录（具体文件契约见 `scripts/topology.py` 和 `scripts/scenes.py`）；`TOUCHPROMPT_OUTPUT_ROOT` 指向仓库外新建、可写目录。必要时指定 `TOUCHPROMPT_PERCEPTION_ROOT` 和 `TOUCHPROMPT_SAM_ASSETS`。不要使用生产控制器或覆盖旧实验。先运行 `topology.py`，再依次对 `pilot` 运行 `scenes.py`、`measure.py`、`auxiliary.py`、`learn.py`；可用 `check_baseline.py` 校验深度数学路径。确认试点后在 `TP_V3_FULL=1` 环境下依次对 `full` 运行 `scenes.py`、`measure.py`、`auxiliary.py`，最后执行 `final_training.py`。所有脚本都在 `scripts/` 下，训练检查点与细粒度结果仅存外部输出目录。
