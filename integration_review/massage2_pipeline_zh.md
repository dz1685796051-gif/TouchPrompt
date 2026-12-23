# 正式手法 2：控制消费与反馈

别名见 [总览](README_zh.md)。以下数值是 **`rc_ws` 当前基础配置的静态读数**，不是对机器人操作的建议、某次实测或安全认证。

## 谁启动谁，谁提供目标

【实现】部署 Action `/omni_task/xleo_massage` 的 `massage_method_2` 交给 `/massage_sequence/task_runner`。先视觉/底盘/颈前置，之后起 `inference_message_forwarder.py`，再起 `massage_techniques2_fsm`（Drake IK/WBC 同进程）。前置的 `primary_arm` 在此表示**人体侧**，不指定先接触的腕；等待转发器节点也不等于收到合格目标。单独 launch 与 Action 的参数和前置不同，`use_sim` 也不等于已经启动物理仿真。源：`S/config/tasks.yaml:211–290`；`S/scripts/task_runner.py:224–286,745–909`；`M/launch/mt2.launch.py:209–277`。

`M/scripts/inference_message_forwarder.py:40–145` 将 `/taihri/inference` 的 `massage_shoulder_right` 前两组转为 `/mt2/perception/keypoints` (`geometry_msgs/msg/PoseArray`)；顺序为 **组0左、组0右、组1左、组1右**。每个姿态用单位四元数，实机帧标 `LINK_HEAD_CAMERA`，戳是转发节点当前时间。`M/src/inference_midpoint_reader.cpp:89–114,217–326,351–392`：每组取 XYZ 中点，选相机 Z 较小的一组，等深选第一组；用配置相机名查**最新** `LINK_BASE←camera`，EMA α=0.4。`GetLatestMidpoint` 是最新平滑值，不保证已被稳定性历史接受。视觉法向、可见位和 `guide_vector` **没有被这条正式链消费**。肩厚估计是另一条消费者；厚度用于力度缩放，不是逐指穴位定位。

## 状态与更新窗口

`M/config/mt2_param.yaml:67–86` 实际序列为 `0→2→1→3→4→5→6→5→7→2→9`，不是简化仿真的六状态，亦不是源码注释列出的所有状态。`8 ERROR` 是异常分支；`10 RESET_HANDOFF` 不在当前正式序列。

|阶段|目标与接触规则|源码（`M/src/states/` 下）|
|---|---|---|
|0 STARTING，2 PREPARE|等反馈/IK；从反馈腕姿到准备位，开指。若启用视觉，初始化要有安全范围内的中点。|`state_starting.cpp:14–50`，`state_prepare.cpp:25–130`，`M/src/massage_techniques2_fsm.cpp:177–209,258–301`|
|1 PRE_APPROACH|闭指；Follow/Await 可按中点加基座偏置 `[.03,.03,0] m` 重规划；稳定性看最近 6 个接受点及与参考误差。Engage/Hold 后不再追新目标。稳定等待超时可告警继续，越界/大跳可重置。|`state_pre_approach.cpp:13–55,108–202,211–289`，`M/src/inference_midpoint_reader.cpp:119–183`|
|3 APPROACHING|两腕同时相向，按腕力分别锁定位姿**指令**。先过阈侧锁住，另一侧按先接触腕的反馈 Y 和半腕距修正；两侧锁定后，反馈双腕 XYZ 的均值更新中心。短暂停持不是恒力阶段。|`state_approaching.cpp:22–81,194–293`，`F/src/move_until_contact.cpp:115–218`|
|4 CIRCULAR_PRESSURE|以进入时两腕**指令中心**做圆压，默认 XZ 平面、半径 0.03 m、周期 0.5 s。不是跟踪每帧视觉法向。|`state_circular_pressure.cpp:33–75,131–205`|
|5 MAINTAIN_CONSTANT_FORCE；6 POINT_PRESSURE；再 5|5 依据腕力和反馈 FK 调整夹紧位移；6 点压是位置轨迹叠加导纳/保护，左右方向由配置取相反号。第二次 5 继承点压末端预压。阶段可顺应扰动，不等于测出肩部运动。|`state_maintain_force.cpp:127–215,248–355,413–475`，`state_point_pressure.cpp:57–125,141–220`|
|7 RETREAT，2 PREPARE，9 EXIT|撤退、展开、开指、回准备、退出。Action/进程正常返回不单独证明做过完整双侧接触。|`state_retreat.cpp:53–169`，`state_exit.cpp:6–22`，`S/scripts/task_runner.py:935–999`|

## 腕力、首次接触与手指

- `FTSensorHelper`：原始 `/{left,right}/force_torque` 经中值、基线扣除、腕姿和传感器安装旋转得到 world 中的力(N)/矩(N·m)。驱动发布原始数据时已有 Fy 变号。MT2 首触用每侧 `max(0,−F_world·运动单位方向)` **严格大于**当段阈值，非力模长，亦非 taxel 峰。名义每侧 15 N；恒力名义每侧 20 N，均受体型配置影响。全局安全检查另看三维力模长连续超限，不是首触判据。源：`F/include/force_control/ft_sensor.h:146–203,245–340,433–465`；`M/config/mt2_param.yaml:121–145,190–221,346–387`。
- **无预定左右先后。** 同一周期左右都过阈时日志可先打印 Left；这不能证明物理顺序。先锁侧不会因此保证全程仍超阈。若轨迹走完单侧未锁会撤退；入段时腕距已达下限还有跳过新接触判定的分支。判断某次执行，至少要有对应状态、腕力/方向、阈值和 early/replanned 日志，不能只看退出码。
- 指型**不是全程固定**：准备开→预接近闭→活动段保闭角→撤退开。按每手 F0/F1/F2 各三关节设置角目标，闭合期间可依腕力改变 PD；实测角可偏离。`/joint_states.name/position` 能读真实指角；`/xlink/hand/mjoint_command` 是命令，`/xlink/hand/mjoint_state` 是可选独立反馈。没有正式 MT2 的逐指握力闭环或皮肤压力 Pa 的证据。源：`M/config/mt2_param.yaml:291–328`；`C/ros2_packages/joint_control/include/joint_control/finger_control.hpp:82–207`。

## 腕姿、参考和回放

Drake 由反馈关节 FK 推算 `LINK_WRIST_L1/R1`；正式 `palm_offset` 为零。XLink 也可能在同名 `current_ee_pose` 发布 Pinocchio FK，帧名可为 `LINK_BASE`，Drake 可为 `world`；查本次 publisher 和 header，不把它当实测指尖。完整链见[坐标页](coordinate_frames_zh.md)。`ReadCurrentPoseCmds` 读上次**请求**的腕目标；IK 在求解前缓存请求，失败可保持上一成功关节目标。命令腕姿、WBC 关节命令、实测关节 FK、指腹触点是四个不同对象。源：`M/src/drake_ik_helper.cpp:59–95,128–189,647–685`；`M/src/ik_gravity_comp_controller.cpp:593–621,828–843`。

【实现】FSM 名义 100 Hz、WBC 500 Hz；常规笛卡尔 reference 是进程内调用，无专用 MT2 reference 流。可查 `[CONTACT]`、`[APPROACH]`、`[FSM-DIAG]`；部署日志路径由 `C/myrobot/scripts/L2Massage.json`、`start_myrobot.sh` 配置。通用 recorder、可选能量 CSV/柔软度窗口各自不同，不保证记录完整 FSM。**12/14 四包没有 MT2 原目标、阶段或命令链；能回看腕和关节，不能还原正式手法一次完整执行。** 见[采集矩阵](data_schema_zh.md)。
