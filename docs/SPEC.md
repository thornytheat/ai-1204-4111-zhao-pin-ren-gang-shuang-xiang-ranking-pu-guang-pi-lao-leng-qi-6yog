# 接口契约与数据规范（SPEC）

## 1. SQLite WAL 持久化表结构

数据库初始化时自动开启 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA foreign_keys=ON`。

| 表名 | 所属模块 | 主键与索引 | 核心字段 |
| --- | --- | --- | --- |
| `exposure_impressions` | M4 | `event_id` AUTOINCREMENT；联合索引 `(candidate_id, job_id, event_ts)`、`(candidate_id, employer_id, event_ts)` | `candidate_id`, `job_id`, `employer_id`, `event_type` (`impression`/`skip`/`click`/`apply`), `event_ts`, `slate_id` |
| `employer_coldstart_quotas` | M5 | `job_id` PRIMARY KEY | `employer_id`, `target_slots`, `delivered_slots`, `priority_weight`, `deadline_ts`, `active`, `updated_ts` |
| `quota_allocation_runs` | M5 | `run_id` PRIMARY KEY | `total_budget`, `allocated_sum`, `created_ts`, `allocations_json` |
| `slate_issuances` | M7 | `slate_id` PRIMARY KEY | `candidate_id`, `issued_ts`, `requested_k`, `returned_k`, `eligible_count`, `coldstart_slots_used`, `ood_flagged_count`, `metrics_json`, `taxonomy_version`, `taxonomy_fingerprint`, `input_fingerprint` |
| `slate_slot_audits` | M7 | `audit_id` AUTOINCREMENT；外键 `slate_id` | `rank_position`, `job_id`, `employer_id`, `bilateral_prob`, `fatigue_multiplier`, `quota_boosted`, `rrf_score`, `taxonomy_version` |
| `taxonomy_version_registry` | M1/M7 | `version_id` PRIMARY KEY | `effective_ts`, `content_fingerprint`, `description`, `registered_ts` |

### 1.1 技能口径版本化（时态口径）

- 配置支持两种形态：单段 `taxonomy`（隐式单一版本，旧行为完全保留）或 `taxonomy_versions` 有序版本数组，每个版本含 `version_id`、`effective_ts`、`synonym_groups`、`renames` 与独立分类树节点。
- 版本解析严格时态：取 `effective_ts <= reference_ts` 的最新版本；早于首个版本生效时间的事件回退到最早冻结版本，解释口径保持稳定。
- 每条历史投递仅按其 `event_ts` 当时生效的版本做归一化：先基础归一化，再同义合并，最后改名。同义合并在单条投递内按集合去重，两个同义技能只计一次文档频次；改名前的投递不会被后续版本回溯改写。
- 每个版本独立计算 IDF 语料与权重表，`VersionedIdfTable` 携带版本指纹、语料规模、同义合并/改名命中次数，供核账核对。
- 版本内容经规范化 JSON 计算 SHA-256 `content_fingerprint`；版本不可变，相同 `version_id` 注册到不同指纹会被拒绝。
- 推荐单签发时冻结 `taxonomy_version`、`taxonomy_fingerprint` 与覆盖全部排序输入的 `input_fingerprint`。对已存在 `slate_id` 的重跑：口径或输入指纹不一致时返回 `400 domain_validation_error`（`SlateCaliberDriftError`），且不写任何 WAL 状态；完全一致时幂等重放，不新增曝光、不重复扣配额。

## 2. HTTP JSON API 契约

所有响应均使用 `application/json; charset=utf-8`。异常时返回 `400`（`invalid_json` / `domain_validation_error`）或 `404`（`not_found`）。

### `GET /healthz`
返回服务版本、`journal_mode`（预期为 `wal`）与 5 张核心表当前行数。

### `GET /routes`
返回全部已注册 HTTP 路由清单（方法、路径、说明）。

### `POST /api/quota`
请求体：
```json
{
  "run_id": "budget_20261204",
  "total_budget": 10,
  "weights": {"job_cs_feed_01": "3.5", "job_cs_ltr_02": "2.5", "job_cs_ads_03": "1.5"},
  "job_employers": {"job_cs_feed_01": "emp_a", "job_cs_ltr_02": "emp_b", "job_cs_ads_03": "emp_c"},
  "now_ts": 1764820800.0,
  "deadline_ts": 1764993600.0
}
```
响应体返回精确守恒的 `allocations` 与 `allocated_sum == total_budget`。

### `POST /api/rerank`
请求体包含 `candidate`、`jobs`、可选 `application_history`、`reference_ts`、`top_k`（默认 5）、`commit_state`（默认 `true`）、可选 `pinned_taxonomy_version`（显式钉住口径版本；缺省时按 `reference_ts` 时态解析）。
响应体返回：
- `slate`：排序槽位列表（含 `rank_position`、`rrf_score`、`bilateral_prob`、`fatigue_multiplier`、`quota_boosted`、`is_ood`、`channel_ranks`）、`deferred_by_diversity` 与 `metrics`
- `rejected_jobs`：被 M3 硬过滤淘汰的岗位及原因列表
- `ood_flagged_jobs`：被 M2 标记为 OOD 的岗位 ID 列表
- `leaked_history_filtered`：被 M1 过滤的未来时间戳历史投递条数
- `impressions_written`：写入 M4 的曝光条数（同 `slate_id` 幂等重放为 0）
- `quota_slots_consumed`：在 M5 扣减的冷启岗位配额映射
- `taxonomy_version` / `taxonomy_fingerprint` / `input_fingerprint`：本单冻结的口径与输入指纹

### `POST /api/exposure/record`
支持单条交互对象（`candidate_id`, `job_id`, `employer_id`, `event_type`, `event_ts`）或 `{"events": [...]}` 批量写入 M4。

### `GET /api/reconcile`
返回跨模块核账报告 `ReconciliationAuditReport`：
- `consistent`：`true` 当且仅当 `discrepancies` 为空
- 校验 `SUM(slate_issuances.returned_k) == COUNT(slate_slot_audits) == COUNT(slate_linked_impressions)`
- 校验 `SUM(slate_issuances.coldstart_slots_used) == SUM(slate_slot_audits.quota_boosted) <= total_delivered_slots`
- 校验 `quota_total_delivered + quota_total_remaining == quota_total_target`
- 校验槽位审计与所属推荐单的 `taxonomy_version` 完全一致（口径错配计数为 0）

### `GET /api/taxonomy/versions`
返回当前生效版本 `current_version`、是否多版本 `is_versioned` 与冻结在 `taxonomy_version_registry` 表中的全部版本（含 `content_fingerprint`）。

### `GET /api/taxonomy/audit`
返回跨推荐单口径核账报告：按口径分组的推荐单/槽位计数、槽位口径漂移数、指纹漂移版本，以及在多个口径下都排过序的岗位清单（同一岗位新旧单排序依据可核对）。

### `GET /api/slates`
返回最近签发的推荐单列表，每条带 `taxonomy_version`、`taxonomy_fingerprint`、`input_fingerprint`。

## 3. CLI 子命令契约

入口命令：`PYTHONPATH=src python3 -m job_bilateral_rerank.cli [--db PATH] [--policy PATH] <subcommand>`

| 子命令 | 说明 |
| --- | --- |
| `demo` | 使用 `sample_data/candidates_jobs_normal.json` 运行两轮重排、曝光衰减排位变化、冷启配额扣减与核账 |
| `degraded` | 使用 `sample_data/degraded_edge_cases.json` 验证极端 logit、OOD 拒识、左闭右开边界与空集安全降级 |
| `taxonomy-upgrade` | 使用 `sample_data/taxonomy_upgrade_scenario.json` 演示 v1→v2 口径升级：同义合并只计一次、旧投递不回溯、推荐单版本钉住、漂移拦截与幂等重放 |
| `taxonomy-versions` | 列出冻结的技能口径版本与内容指纹 |
| `taxonomy-audit` | 输出跨推荐单口径核账报告 |
| `rerank --input FILE [--top-k K] [--no-commit] [--taxonomy-version ID]` | 对指定 JSON 样本执行重排，可显式钉住口径版本 |
| `record-exposure --candidate-id ... --job-id ... --employer-id ... --event-type ...` | 写入单条交互事件 |
| `quota-status` | 输出当前冷启岗位配额余额表 |
| `reconcile` | 输出跨模块核账结果 |
