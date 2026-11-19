# Continuation-budgeted L=24 激活门槛预注册

L=12 和 L=16 的旧 BS 队列年龄均未超过 1，无法辨识 continuation 机制。本批次保持三臂规则与 75% 预算不变，只把平均任务量提高到 24 Mbit，并先运行 64 帧激活检查。

- 三臂：`legacy`、`budgeted_0p75`、`continuation_budgeted`；
- `L_mean=24 Mbit`、`L_std=3 Mbit`、`J=10`；
- 64 帧，环境种子 `155921, 196613`，策略种子 `42`，全部 CPU；
- 激活门槛：至少一个 continuation 运行出现 `max_old_bs_age_frames > 1`，且年龄/份额轨迹有限、能量不超过 75% 旧任务预算、物理守恒检查无错误。

若激活门槛失败则停止，不再盲目延长帧数。若通过，再另行冻结 512 帧比较；64 帧数据只验证机制是否被调用，不用于效果优劣结论。
