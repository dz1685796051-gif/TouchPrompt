# TouchPrompt × 小六：接口审阅（2026-12-23）

**结论：现有系统可以支撑离线接口设计，不能据此认定 TouchPrompt 已经在正式手法 2 中跟踪肩部并闭环控制。** 感知输出逐帧网格和双肩候选点；正式控制器在接近前消费中点，接触后主要用双腕反馈；历史两触实验确实消费过更新后的第二目标，但使用的是工程人体碰撞代理。这三条链的帧、时间和接触事件不能直接相等。

## 阅读顺序

| 要回答的问题 | 交付 |
|---|---|
| RGB-D 怎样变成肩部候选、法向和消息？ | [人体感知](perception_pipeline_zh.md) |
| 哪只手先接触？何时还能改目标？ | [正式 MT2](massage2_pipeline_zh.md) |
| 从相机到基座、腕、指腹和人体局部系怎样变换？ | [坐标及变换方向](coordinate_frames_zh.md) |
| 人体动、相机也动时，现在哪里在跟踪？ | [运动补偿](motion_compensation_zh.md) |
| 哪些消息已录？能按什么时钟重放？ | [信号字典与同步](data_schema_zh.md) |
| 第二次按压是否真的用了第一次触觉？ | [归档两触实验](historical_two_touch_zh.md) |
| TouchPrompt 接什么输入？哪些证据未齐？ | [模型接口与缺口](gap_analysis_zh.md) |

`code/` 是**只读源码导航**：五份 CSV 给出所属仓库、路径、符号、行段及核查目的；不复制其他仓库源码，不含可向硬件下发指令的程序。点击：[感知](code/perception/sources.csv) · [控制](code/massage2/sources.csv) · [几何](code/geometry/sources.csv) · [录制](code/recording/sources.csv) · [两触](code/two_touch/sources.csv)。

## 溯源约定

各页统一用以下别名；冒号后是当前源码行段，函数名/JSON 字段优先于行号。提交号是本机检查时的 HEAD 锚点，不保证历史 bag 由这一提交生成，也不把工作区文本等同于历史版本。

|别名|本机原始位置|锚点|
|---|---|---|
|`P`|`~/桌面/TAIHRI-xiao6-sense`|`0f16e49`|
|`C`|`~/rc_ws`|`bca0d2f`；`M=C/ros2_packages/massage_method/massage_technique2`；`S=C/ros2_packages/massage_method/massage_sequence`；`F=C/ros2_packages/force_control`|
|`V`|`~/桌面/VT3Dbody`|本地工作区；`X=V/xiao6_pipeline`|
|`T`|`~/桌面/tactile`|`bc913f0`|
|`TP`|本 Git 仓库，原工作树 `V/TouchPrompt_GitHub`|`f7c1e90cb71e`（V2.3）|
|`H`|`~/桌面/VT3Dbody_本地归档_20261124/outputs/scenario2_visuotactile_20261106_v3`|历史两触运行；以原报告字段及审计为证|

**证据标签：**【实现】指源码/配置中存在；【记录】指留存元数据或历史运行摘要；【缺口】指在此范围没有对应实现或足够证据；【建议】为下一阶段设计，不是现行行为。静态默认值不等于录制时实参，历史审计不是本次复跑。此次只读查原系统；仅在独立分支新增本文档集。没有启动机器人、ROS、训练、回放或 MuJoCo。无原始录包、图像、人员轨迹、授权网格、模型、权重、凭据或私有源文件进入此目录。
