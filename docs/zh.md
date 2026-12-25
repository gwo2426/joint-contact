# Joint Contact · 机械臂接触感知

从机械臂自身的关节信号学习自由运动时需要的力矩或电流。用实测值减去预测值，得到每个关节的残差。残差突然增大可以提示接触，也可能来自换向、负载改变或训练覆盖不足。

这是对 [FACTR 2](https://arxiv.org/abs/2606.12406) 中 NEXT 与 FIRST 的独立实现。项目提供只读采集示例、训练、离线回放、在线推理和行为克隆采样工具。原论文作者的实现见 [factr2_next](https://github.com/philiphan0109/factr2_next)。

## 先跑一次合成实验

在仓库根目录使用 Python 3.10 或以上版本。演示无需连接真机。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
joint-contact demo demo
python -m pytest -q
```

打开 `demo/mixed.svg`。灰色是预热区，橙色是模型触发区。J2 和 J5 各加入一次模拟力矩脉冲。对照 `demo/results.json` 中的 free 和 mixed，两段运动轨迹相同。各轴纵坐标单独缩放。重复运行请换一个输出目录。

![合成实验的六轴力矩残差](demo.svg)

## 接入实际机械臂

1. 按[采集接入说明](adapters.md)准备带时间戳的关节角、速度、目标角和力矩或电流。统一为弧度、弧度每秒、N·m 和 A。一个 setup 对应固定的机器人、工具、载荷、固件和信号换算方式。
2. 独立录制自由运动训练、验证和测试集。可从 600、60、300 秒开始。补充多姿态静止、启停及换向。接触试次单独保存。
3. 检查有效窗口、时间断段和各轴活动范围。松灵 PiPER 主从遥操作要确认读到从臂反馈，以及对应的主臂目标。遨博 AUBO 在固定倾角遥操作下 J5 可能几乎不动，需要检查归一化是否放大微小偏移。
4. 按下列示例训练并评估。命令假设已准备好对应文件。推理使用最近 50 帧，目标采样率 100 Hz。断流后重新预热。实机吞吐量、延迟与设备适配性需要现场验证。

```bash
joint-contact check train.h5 --setup c5-a
joint-contact train --train train.h5 --val val.h5 --setup c5-a --preset aubo-v6 --model c5.pt
joint-contact replay test.h5 --setup c5-a --model c5.pt --free
joint-contact replay task.h5 --setup c5-a --model c5.pt --trace trial.csv --plot trial.svg
joint-contact stream --setup c5-a --model c5.pt < telemetry.jsonl
```

PiPER 使用独立的 setup 和模型，预设名为 `piper-v4`。它与 AUBO V4 含义不同。新机械臂可采用 `next`，只有电流时用 `--target current`。电流残差和力矩残差应分开比较。

## 把模型接到任务里

- **叠螺母**。先记录持件悬停和接近但没有触碰的对照。把第一次接触、是否卡边、落座和松爪后是否叠稳分开标注。结合侧视画面判断间隙和倾斜。
- **夹取物体**。额外记录夹爪开度、夹爪负载和物体是否随夹爪离开支撑面。空夹、夹住、滑落与碰桌要分别判断。腕部残差不能直接换算成指尖夹持力。
- **FIRST 重采样**。回放导出的 phase 为 -1 未知、0 自由运动、1 接触前一秒、2 接触。仅对行为克隆训练集按权重抽样，保留完整验证集和测试集。接触前标签依赖未来信息，只能离线生成。

以上任务判据需要独立视频或现场标注验证。保留原有急停、防护和限位。本项目不下发控制命令，不用于安全停机或主臂力反馈。开源版没有实机权重和原始数据。详见[方法与评估](method.md)。
