# 坐标链：把同一个点变到同一时刻的同一帧

统一用 `T_A←B` 表示把 B 系坐标表达为 A 系。`p_A=R p_B+t`，法向或方向 `n_A=R n_B`，不加平移。ROS pose 的四元数字段按 xyzw；某些控制配置写 wxyz，不能直接拷贝数组。以下是**不同代码路径**，不是一条已经标定好的乘法链。

|源→目标|已有行为|证据与局限|
|---|---|---|
|MHR→相机光学|TouchPrompt 解码将原生坐标乘 `[.01,−.01,−.01]` 后加 `t0`，单位 m；感知线上对 `pred_vertices/pred_keypoints_3d` 加 `pred_cam_t` 后另按深度比例校正。|`TP/sprints/probe_v2_2/scripts/common22.py:29–41`；`P/demo_inference_fast_sam_final.py:214–249,324–332`。区分模型坐标、网络已变换的输出与线上尺度，勿二次变换。|
|人体视觉 `world_vertices` → 线上位置|生效 `BASE2CAM` 实为单位阵，`sam_result_to_mesh` 乘它并不产生真正的基座坐标。可选旋转推理会连同 K 一起转图；默认关闭，不把某包的像素朝向推广到其他包。|`P/meta_info.py:39–45`，`P/xiao6_perception.py:515–526,3733–3745`。JSON 的 `__frame_id__` 是秒，不是空间 frame。|
|感知内 TF 支路|latest `LINK_ARM_BASE←LINK_HEAD_CAMERA` 约 20 Hz 刷新，失败可沿用缓存；用于可选棋盘，非人体主链。棋盘光学点直接套该变换；未见此处另乘 optical→head 安装边。|`P/xiao6_perception.py:447–468,1839–1863,2743–2794`。`LINK_ARM_BASE`（无侧）不等于 `LINK_BASE` 或 `LINK_ARM_BASE_L/R`；查当次树中是否存在。|
|控制中点 → 基座|正式转发器重标 `LINK_HEAD_CAMERA` 和当前时刻；reader 查最新 `LINK_BASE←配置相机`，再滤波。不是按曝光时间查光学系 TF；也不能靠改 frame 名补齐坐标轴。|`M/scripts/inference_message_forwarder.py:50–99`，`M/src/inference_midpoint_reader.cpp:217–326`；`C/ros2_packages/model_interface/include/model_interface/sensor/camera_tf.h:81–101`。|
|12/14 腕重投影标定|历史 `T_base_to_cam` 定义为 `p_optical=R p_LINK_BASE+t`，即 `T_optical←base`，反投到 base 要取逆。8 个静态可见腕姿拟合，留一平均 2.56 px，三维残差中位 22.59 mm。|`X/results/hand_eye_T_base_to_cam.json`，`X/results/wrist_calibration/diagnostic.json:39–47,194–206`。不是独立验证的指腹外参，更不是移动头相机任意时刻的固定外参。|

## 机器人：腕不是掌，掌不是指腹

【实现】`C/ros2_packages/sim_robot/urdf/ftl_xleo.urdf`（以下 `s=L/R`）与 `C/ros2_packages/xlink_driver/launch/xleo.launch.py:74–113`：关节反馈驱动 `robot_state_publisher` 的活动边；固定边是 `/tf_static`。另有两条 FK 发布端，不依赖查腕 TF 来产生腕反馈。

- 公共根：`world → BASE_X → BASE_Y → LINK_BASE → LINK_WAIST_M0 → LINK_WAIST_M1 → LINK_WAIST_M2 → LINK_WAIST_M3`。底盘和腰部不是恒定世界变换。URDF `:40–70,153–327`。
- 腕分支：`LINK_WAIST_M3 → LINK_ARM_BASE_s → LINK_SHOULDER_s0 → s1 → s2 → LINK_ELBOW_s0 → s1 → LINK_WRIST_s0 → s1`（省略项延续同一 link 前缀）。URDF `:541–545,585–929,1367–1371,1411–1755`。
- 相机分支：`LINK_WAIST_M3 → LINK_NECK_M0 → LINK_NECK_M1 → LINK_HEAD_CAMERA`，最后一段固定，之前随腰颈变化（URDF `:373–498`）。相机**不在腕上**。`T_wrist←camera(t)=inverse(T_base←wrist(t))·T_base←camera(t)`；若输入是光学坐标，还需实证 `T_head_camera←optical`，不靠名称推断。
- 两条并列末端：`LINK_WRIST_s1 → LINK_PALM_s` 与 `LINK_WRIST_s1 → LINK_HAND_BASE_s`。腕→手基平移约 55.5 mm、左右安装旋转相反；腕→掌为另一固接。手基→`LINK_Fi_s0 → LINK_Fi_s1 → LINK_Fi_s2 → 指腹/具体 taxel`（每指三角）。末节→真实触点还需安装几何、通道映射与接触估计。URDF `:932–1325,1759–2144`；`X/results/calib_frames/201727/{tf_static,chains}.json`；`X/results/hand_eye_status.json:2–10` 标记指尖独立标定 blocked。
- 腕力传感器：左右各自安装旋转，`R_world←sensor=R_world←wrist · R_wrist←sensor`。该路径旋转力、矩但不做从腕原点到指腹的力臂换算，不能给出单个指腹的力。`M/config/mt2_param.yaml:384–387`，`F/include/force_control/ft_sensor.h:264–340`。

## 人体：四种不能互换的参考

① MHR 原生根/关节帧，用于人体姿态与根相对误差；② MT2 前置根据双肩中点得到的肩轴/机器人基座内的物体中点，并非六自由度人体 TF；③ 两触实验的 `human_right_upper_arm` 刚体系（每事件 `xpos/xmat` 可取，见[历史实验](historical_two_touch_zh.md)）；④ `tactile` 的局部切平面 chart，中心来自本次触点，方向受重力投影约束（`T/docs/real_robot_handbook.md:55–63`）。【缺口】没有证据它们在真实任务中已对齐并连续广播。未来记录必须保留点的语义、父/子帧、单位、时间域、变换方向和外参版本。
