# 真机信号字典与同步：可回放不等于同刻采样

【记录】12/14 四包依次为裸露参考、覆毯无触、第一轮点按、重复点按；是独立录制，不拼成连续运动。以下数量取最后一包 `X/bags/xiao6_20261214_202238_blanket_touch10_left_middle_repeat_120s/metadata.yaml:3–122`：MCAP，**88.126 s、17 话题、156852 条消息**。频率为条数/实录时长，不是曝光率、控制频率、延迟或实时保证。`X` 等别名见[总览](README_zh.md)。

## 实录信号表

表内各行均可按 bag 接收时间回放原消息；左右数量均先左后右。类型写 ROS 包及消息名，省略中间的 `/msg/`。

|话题|类型；条数；约 Hz|单位及空间帧|时间戳、能回放什么|
|---|---|---|---|
|`/taihri/camera/left/image_rect_color`|`sensor_msgs/Image`；2640；29.96|校正左图 `bgr8`，像素；左目 optical|Header 与接收戳；可回看图像。|
|`/taihri/camera/depth_registered`|`sensor_msgs/Image`；2622；29.75|注册深度 `32FC1`，m，与左图同光学系|Header 与接收戳；仅用有效正深度。**不是 2640 对 RGB-D。**|
|`/taihri/camera/left/camera_info`|`sensor_msgs/CameraInfo`；2644；30.00|像素内参、图像尺寸；光学帧 `zed_left_camera_optical_frame`|Header 与接收戳；离线提取要求图、深度、内参三者同非零 Header 且唯一；校正图反投影用 P，而线上 ROS 感知入口读 K。|
|`/taihri/inference`；`/taihri/mesh`|`std_msgs/String`；各 1576；17.88|相机轴下动作候选 XYZ(m)、法向、可见位；或 float32 顶点(m)与 int32 面索引|无标准 Header；应用 JSON 时间和接收时间分别保留。可解码非空载荷；缺失字段不得补成人体姿态。同数量不能证明配对或被 FSM 消费。|
|`/left/tactile_taxel`；`/right/tactile_taxel`|`std_msgs/UInt8MultiArray`；8766/8770；99.47/99.52|每手传感通道；原始 ADC，无已验证三维点或 Pa|**无设备 Header**，以 bag 接收戳排序。左手审计为 445 个 uint8、offset=0；历史布局不可套用。可复算窗口能量，不可据全手峰断言哪指首次触及。|
|`/debug/left/tactile_image`；`/debug/right/tactile_image`|`sensor_msgs/Image`；各 8825；100.14|手部重排灰度图 `mono8`；像素强度不是压力|驱动调试图的 Header；与裸数组条数不同，不能按序号把图戳回填给 ADC。|
|`/left/force_torque`；`/right/force_torque`|`geometry_msgs/WrenchStamped`；8769/8770；99.51/99.52|原始腕力(N)、矩(N·m)；每侧传感器轴，不是指腹力|当前驱动用节点时间并翻转 Fy；应保留实际 Header/接收戳。回放原始六维量，不等于 MT2 变换、去基线后的分侧阈值事件。|
|`/left/current_ee_pose`；`/right/current_ee_pose`|`geometry_msgs/PoseStamped`；43807/43805；约 497.1|腕 FK：m、四元数 xyzw；查 Header 的 `LINK_BASE` 或 `world`|Header 与接收戳；历史左腕离线门控取 `LINK_BASE`。可回放腕姿，不是参考命令、指腹位置或人体位移。|
|`/joint_states`|`sensor_msgs/JointState`；3816；43.30|按 `name` 对应实际关节，转动 rad、移动 m；用 URDF 连杆解释|Header 与接收戳；有样本时可取指角/算名义 FK，间隙不构成连续轨迹。|
|`/tf`；`/tf_static`|`tf2_msgs/TFMessage`；1638/2；18.59/静态|逐 transform 的父/子帧、平移 m、四元数|每条边各有 Header，另有消息接收戳。2 条静态消息不等于 2 条边；不保证存在指定时刻 optical→base 完整链。|
|`/robot_description`|`std_msgs/String`；1；一次|机器人 URDF；固定与活动连杆关系|无传感器 Header；可查模型，不替代关节采样和实际安装标定。|

格式与驱动位置见[录制导航](code/recording/sources.csv)、[坐标说明](coordinate_frames_zh.md)。`T/assets/tactile/tactile_layout.yaml:7–25,34–52` 登记的是 360、396、424 值布局；无该版 445→指节/指腹的受验证映射。metadata 中没有 MT2 转发四点、原始目标、阶段、首触事件、腕参考、手指命令、完整人体姿态或骨架 TF 专用流。没有原消息就不标“可回放”。

## 哪个时间在比较？

- 【实现】`X/audit_xiao6_bags.py:63–124,263–315` 把接收时刻减去该包未过滤的第一条记录时间，得到 `bag_s`；按闭区间选窗并取最近样本，不跨缺口插值。相机可用同 Header 三元组，跨模态只能另算时间差。感知在取帧/解码后可能重打本地时间，MT2 转发器再打一次，均非硬件曝光证据。
- 【记录】裸参考包和无触包分别有 713、524 组无歧义相机三元组；这不是末包计数。末包 10 个候选窗保留 6 个有触觉、关节和左腕样本的窗口，只有 1 个在峰前后 50 ms 内有**窗内关节**。末包左 taxel、左腕、关节最大接收间隙分别为 50.333 ms、38.025 ms、4459.495 ms；第一轮关节达 5669.372 ms。`X/results/audit_summary.json:16–46,60–89,184–223`；`X/results/valid_contacts_audit.csv:12–21`。
- 【记录】末包 W01：靠近触觉峰的 RGB 接收晚 13.043 ms，但窗内关节晚 758.251 ms；W04 的不限窗最近关节在峰前 480.931 ms，窗内实际选项却晚 713.289 ms。不能用腕姿接收很近来填指关节缺口。见 `X/results/touch_wrist_gate.csv:10–15` 与 `X/results/calib_frames/202238_W01_peak/frame.json:8–20,102–105`。
- 【记录】另一套提取先找窗内关节，再找最靠近该关节的图；两轮 14 个 touch 的绝对接收差（中位 / 最大，ms）：相机–关节 **14.76 / 23.15**，关节–触峰 **106.99 / 758.25**，相机–触峰 **117.34 / 752.47**。`X/results/calib_candidates/extraction_summary.json:43–62`。选择条件不同，不混报两套抽帧差值。
- 【缺口】曝光→推理、设备采样→ROS、目标发布→控制消费的端到端延迟，以及各设备相对钟差均未由上述差值识别。全手 ADC 峰、腕力阈值、第一处皮肤接触是三种事件。

## 派生输出怎么用

`X/results/progressive_status.json`、`touch_wrist_gate.csv`：第一轮 8/10 窗保留，其中一窗为不确定短暂再接触，最终 7 个名义点；末轮 6/10 窗保留、6 个名义点。点是窗内关节计算的名义 F1 指腹，不是独立实测的触点。静态腕/掌拟合 8 帧的留一均值 2.56 px、三维残差中位 22.59 mm；指尖独立标定仍因缺实测偏置及可见标注而 blocked（`X/results/hand_eye_status.json:2–10`）。比较同像素代理时保留 `proxy` 标签；它不能补写当时的探测命令。模型所缺输入见[缺口表](gap_analysis_zh.md)。
