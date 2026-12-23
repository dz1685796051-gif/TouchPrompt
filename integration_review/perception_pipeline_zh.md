# 人体感知：从 RGB-D 到正式控制入口

仓库别名见 [总览](README_zh.md)。以下为【实现】，除明确标作【记录】的内容。主链是 `start_xiao6.sh → run_xiao6_perception.sh → xiao6_perception.py`；不要用名称相近的独立 demo 推断线上行为。

### 输入、内参与推理

|环节|正式路径及边界|原始位置|
|---|---|---|
|取 RGB-D|一键入口默认 ZED SDK：一次 grab 取左图与左目配准深度，SDK 配置米、IMAGE 坐标，HD720/30 是请求值。内参来自左相机标定 fx/fy/cx/cy，深度非有限置零。取完帧后打 `time.time()`，不是曝光时间。|`P/start_xiao6.sh:68–81,124–126`；`P/xiao6_perception.py:474–508,557–567,660–676`|
|ROS 替代入口|单用内层启动脚本默认 ROS。读 `CameraInfo.K[0,4,2,5]`、宽高，启动取内参快照。左图/注册深度近似同步（队列 5、容许 50 ms）；注册失败的退化模式可配最近深度，不查年龄。`32FC1` 为 m，`16UC1` 为 mm；压缩深度有独立头和反量化。解码入槽后重新打本地秒戳。|`P/run_xiao6_perception.sh:67–98`；`P/xiao6_perception.py:724–770,846–873,888–952,965–990`|
|输入模型|深度先用于按默认 1.5 m 背景阈值过滤 RGB；该阈值不是人体尺寸标定。传入 RGB 和 K 做 Fast SAM 3D Body；不是将深度当额外网络通道。|`P/xiao6_perception.py:416–444,2099–2119`；`P/rt_sam_3d/Fast-SAM-3D-Body/sam_3d_body/sam_3d_body_estimator.py:717–734`|
|深度拟合|给预测顶点/关键点加 `pred_cam_t`，渲染 mesh 深度，与相同像素的有效注册深度比较。用 mesh 深度 30%–70% 分位带上的实测/预测中值比 `s`，整体 XYZ 乘 `s`，无额外平移。渲染器使用单焦距 fx、真实主点，不保证等价于 fx≠fy 的完整投影。前臂局部比例默认关；单点 ToF 替换针对 pinch 动作，非 MT2。|`P/demo_inference_fast_sam_final.py:214–263,283–332`；`P/xiao6_perception.py:2171–2203,2300–2347`|
|输出边界|模型可给 `pred_vertices`、`pred_keypoints_3d`、`pred_joint_coords`、`pred_global_rots`、`global_rot`、体/手姿态参数。原生 127 骨架关节≠映射的 70 个关键点。关键点随深度校正，不能把未校正模型结果与校正后的表面直接混合。正式 ROS 主链并未发送完整形姿参数或骨架 TF。|上述估计器 `:757–779`；同子树 `models/heads/mhr_head.py:457–469,589–621`；`P/xiao6_perception.py:2317–2362,2535–2542`|

### 肩贞、肩前：能证实的只有候选点和分组

`P/predefined_action_new.json:11–17`、`P/Handover_README.md:66–89` 与 `C/ros2_packages/massage_method/xleo_control/xleo_control/components/BODY_SHAPE_ESTIMATOR.md:23–41` 合读：索引按当前 MHR 拓扑，**两列是机器人操作手字段，两行是人体身体侧**。控制文档称每组是肩后/前两点；不是具名医学标注。

|动作 `massage_shoulder_right`|人物侧|`robot_left_index` → `left_position`|`robot_right_index` → `right_position`|
|---|---|---:|---:|
|`points[0]`|右肩|7774|8021|
|`points[1]`|左肩|6724|6889|

`mesh_to_info` 直接取当帧顶点位置；`guide_vector` 为关键点差 `kp[69]−kp[5]` 和 `kp[7]−kp[62]`，未归一化，不是表面法向。配置中 `related_joints` 不决定实际取侧。`visual_servoing` 的 7512/6257 是另一对前置定位参考，勿混入表。控制消费**每对中点再选一侧**，不是左右腕各去一个穴位。`T/docs/huang_technique_alignment_plan.md:15–21` 给出肩前/肩贞精度要求，未给这四个顶点的穴名真值。【缺口】不可将“后/前”、点序、医学穴名、先接触哪只手互相替代。`T/real/export_acupoint_predictions.py:60–106` 可写离线三维预测 CSV，并非 MT2 订阅源；`T/README.md:7–14,39–45` 的骨性标志点加偏移也不是此处点位算法。

### 法向、帧与序列化

`P/demo_inference_fast_sam_final.py:353–386,428–469,479–495,536–564`：按面绕序叉积，取顶点两环邻面，以面积及面心距离高斯权重（σ=0.05 m）求和归一化；退化回 `[0,0,1]`。可见性 0=背后/出画，−1=比传感器表面深超过 0.10 m，1=其余；深度无效也可能返回 1。**法向不是腕力方向，可见位不是物理接触位。** 当前有效 `BASE2CAM` 为单位阵，正式人体输出数值仍在相机轴下；控制端的第二次变换见[坐标](coordinate_frames_zh.md)。

|发布|载荷与消费差异|
|---|---|
|`/taihri/inference`，`std_msgs/msg/String`|JSON `__frame_id__` 是本地秒时间；`动作名.points[]` 含左右位置(m)、法向、可见位、可选引导向量。无人的记录可只有时间。MT2 转发器只取上述两组的四个 XYZ，重打戳，不转发法向。|
|`/taihri/position`、`/taihri/visibility`，String|首 token 时间，按动作**先所有左点，再去重右点**；MT2 段是 7774、6724、8021、6889。不能按转发器 PoseArray 的顺序解平铺流。|
|`/taihri/mesh`，String|时间标识、`vertices/faces` 的 base64 数据与 `v_shape/f_shape`；float32 XYZ、int32 三角面，空帧可为 `[0,3]`；没有标准空间 Header。|

源：`P/xiao6_perception.py:1152–1189,2232–2245,2328–2362,2506–2542,3352–3378`；`M/scripts/inference_message_forwarder.py:40–145`。【记录】12/14 四包有 inference、mesh 的消息计数；未据此断言每条非空或每帧都包含全部字段。连续更新与目标是否消费是两个问题，见[动态感知](motion_compensation_zh.md)。
