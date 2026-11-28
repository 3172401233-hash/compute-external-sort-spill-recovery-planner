# compute-external-sort-spill-recovery-planner

规划外排序 spill、manifest 和恢复。

> **注意：本项目不执行真实查询。** 它只是一个纯元数据层面的恢复规划器：
> 不读写真实 run 文件、不执行排序/合并、不连接任何执行引擎。输入是崩溃后
> 观察到的快照（run 元数据、文件大小、manifest 内容、崩溃点），输出是一份
> 确定性的恢复计划，由调用方自行决定是否执行。

## 背景

外排序在合并阶段节点崩溃后，磁盘上可能同时存在：

- 已提交进 manifest 的健康 run（可安全合并）；
- manifest 未提交的 run 文件（可能属于失败的 attempt）；
- 尾部被截断的损坏文件；
- 被中断合并的部分输出（partial output）；
- 已提交合并输出但尚未清理的输入 run。

如果恢复时把未提交的旧 attempt 文件和重算结果一起合并，同一行会被合并
两次。本规划器的核心目标是避免这种重复。

## 组成（`spill_recovery.py`，兼容 Python 3.8.2）

- `SpillStateMachine` / `RunState`：run 生命周期状态机
  （`SPILLING → SPILLED → COMMITTED → MERGING → MERGED`，以及
  `ORPHANED` / `CORRUPT` / `EMPTY` 终态），非法迁移抛出
  `IllegalTransitionError`；合并中断可回滚 `MERGING → COMMITTED`。
- `RecoveryPlanner.plan(query_id, runs, manifest, crash_point)`：输入
  query、run ID、文件范围（键区间 + 字节数）、排序键、attempt、manifest
  和崩溃点，输出 `RecoveryPlan`：
  - `mergeable_runs`：可安全合并的 run（仅 manifest 已提交且校验通过、
    非空、未被合并消耗的 run）；
  - `recompute_ranges`：需要重算的键区间（损坏/丢失文件的 run，以及未被
    健康 run 覆盖的孤儿 attempt 范围；重叠区间会合并）；
  - `duplicate_risks`：重复行风险（未提交 attempt 文件、被中断合并的
    部分输出、已合并但仍挂在 manifest 的输入），附缓解措施；
  - `cleanup_actions`：清理动作（删除孤儿文件、损坏文件、部分输出、
    已被合并消耗的输入、空 run 文件）。

## 保守策略

- 未提交的 run 文件一律不采用，标记为重复风险并计划删除；
- 任何文件损坏（缺失 / 尾部截断）使整个 run 失效，其键区间进入重算；
- 孤儿 attempt 的范围若已被健康已提交 run 覆盖，则**不**重算（重算本身
  也会造成重复）；
- 空 run 直接排除，不重算；
- 键区间为闭区间，区间减法在边界上保守（宁可多算边界键，由执行方去重，
  绝不漏算）。

## 测试

```bash
python -m unittest
```

覆盖：manifest 丢失、部分文件（缺失 / 尾部截断）、重复 attempt、
重复合并（中断合并回滚 / 已提交合并输出的输入清理）、空 run、
重算区间合并、状态机合法/非法迁移。所有测试均为纯元数据模拟，
不执行真实查询。
