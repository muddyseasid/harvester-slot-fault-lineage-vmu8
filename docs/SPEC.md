# 技术规格说明（SPEC）

## 1. 系统定位与模块拓扑

`harvester_slot_index` 聚焦跨区收割机档期增量索引发布与坏机撤单回滚场景，采用 7 个物理隔离的功能子包构建严格有向无环图（DAG）：

```
combine_feed_parser (M1) ──▶ header_width_index (M2) ──▶ county_grid_shard (M3)
                                                               │
harvest_sync_audit (M7) ◀── harvest_epoch_swap (M4) ◀──────────┼── fleet_avail_retriever (M6)
                                    ▲
                                    │
                            clutch_fault_revert (M5)
```

- 跨模块访问仅经 `__init__.py`、`contracts.py` 或 `service.py` 暴露的公开契约完成，禁止穿透其他子包的私有实现文件。
- 所有状态持久化由 `core/harvest_wal_db.py` 统一封装 SQLite WAL (`PRAGMA journal_mode=WAL`) 与原子文件替换逻辑。

## 2. 索引发布与世代切换协议

1. **流式解析与半开区间校验**：`combine_feed_parser` 强制要求 `[window_start, window_end)` 满足 `start < end`，统一转换为 UTC ISO-8601，按 `(machine_id, window_start, window_end)` 保留最大 `seq_no`，并拒绝同机重叠区间。
2. **倒排段与显式优先级裁决**：`header_width_index` 按 `(-priority, rule_id)` 排序农艺规则，高优先级安全约束（如水田履带锁、丘陵县幅宽上限）不可被低优先级促销规则覆盖。
3. **网格分片与配置哈希绑定**：`county_grid_shard` 按 `county_code:g{lat_cell}_{lon_cell}` 分片并剔除所有已登记 Tombstone；查询分片前强制比对活跃 `config_hash`。
4. **乐观锁切换与三模块广播**：`harvest_epoch_swap` 在 `BEGIN IMMEDIATE` 事务内校验 `WHERE id = 1 AND revision = ?` 推进世代指针，并在提交后向 `county_grid_shard`、`fleet_avail_retriever`、`harvest_sync_audit` 广播新 `config_hash`。

## 3. 坏机撤单回滚与分级隔离策略

- 故障分级按机械失效码与遥测阈值裁决：
  - **永久封杀 (HARD_BAN)**：仅当故障码属于 `permanent_fault_codes`（`CLUTCH_SLIP_CRITICAL`、`HYDRAULIC_PUMP_FAIL`、`HEADER_GEARBOX_JAM`），或非失效码出现**显著**遥测越限（超出阈值 `slight_drift_margin`）时成立。写入 `permanent=1` 不可复活删标记。
  - **软降权 (SOFT_DOWNWEIGHT)**：传感器轻微漂移（越限幅度小于 `slight_drift_margin`）或 `ADVISORY` / `DEGRADED` 码，写入 `permanent=0` 可撤销标记，**不封杀召回**，仅在检索排序中按 `soft_downweight` 降权。
- 非永久标记仍保留机具档期 posting，检索候选对排序可见；`recommission` 复机可清除软标记后恢复满权召回。
- 永久封杀且启用回滚时，执行世代回退并二次压缩恢复世代，防止坏机在健康世代复活。
- 若尚无可用健康世代，则触发熔断器 (`circuit_open=1`)，检索服务返回带 `CIRCUIT_OPEN_FALLBACK` 标识的安全空结果集。

## 4. 世代谱系保全

- `harvest_epoch_history` 为追加式谱系：回退到既有健康世代时**只重绑 `config_hash`/`revision`，不改写该世代原始 `manifest`/`status`**；回退不覆盖被动世代的历史记录。
- 若撤单时活跃世代已是健康世代（未存在更新候选世代），则不自我回退，仅在原地刷新指纹并广播，避免抹除健康世代谱系。

## 5. 检索校准与批处理一致性

- 多路通道（空间邻近度、农艺匹配度、档期可靠度）采用每请求独立的 Z-Score 标准化或倒数秩融合（RRF），避免量纲差异导致单一通道支配总分。
- 软降权故障标记在可靠度通道**校准前**乘入 `soft_downweight`，保证轻微降级机具仍被召回、但其排序明确低于健康同业。
- Softmax 置信度计算采用局部极值平移 `exp((s - max_s) / T)`，防止极端 logit 引发浮点溢出。
- `search_batch(requests)` 对每条请求独立计算特征校准与确定性平局序 `(-fused_score, distance_km, machine_id, window_start)`，确保 `batch=1` 与 `batch=N` 返回完全一致。
