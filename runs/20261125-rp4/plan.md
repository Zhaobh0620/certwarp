# RP4 预登记（开发集上 v4 修复前场的修复重复性）

> 实现员写于 2026-11-25（`TZ=America/Chicago date` 读数 17:52 CST 起草），任何修复之前提交。任务书：runs/20261125-rp4/任务书.md（main 71dc0013）。

## 设计

| | RP4 |
|---|---|
| 假设 | 同一个修复前场、同一配置、同一代码的 GPU 修复，重复 3 次，证书结论、轮数、Dice 会不会变 |
| 改动 | 没有新臂，不改任何参数。R1 = HS 运行自己的修复（hs_v1 的 RSHx24_c600 与 RSHx24_rest600，只读记录，不重算）；R2、R3 = 同样的 19 个修复前场（hs_v1 的 SHx24_first5 与 SHx24_rest600 的 field_0600.npz）再修两次 |
| 预期 | 不写数字 |
| 判定 | 只描述，不设门：每次重复的过证书数、撞保险丝数、失败数，每对的轮数、内层结束原因、任务时钟，修复后 19 对 seg35 / seg4 均值，以及每对三次之间 seg35 的极差。不用于任何选择，方法不变；结论只写"观察到什么" |

## 输入

- 修复前场：hs_v1/runs/SHx24_first5/<对>/field_0600.npz（前 5 对）与 SHx24_rest600/<对>/field_0600.npz（其余 14 对），2026-11-25 用 T7 的 restore.py 还原（38 个文件，按 move.tsv 核过 sha256）。每对的 sha256 要同时等于 HS 的 run.json 检查点、R1 repair.json 的 source.field_sha256 与 move.tsv 的值，否则不跑。
- 开发集 19 对（stage_L2R_val_v1，0438-0439 … 0456-0457），只用这 19 对；真值只在评测子进程里读（HS 的 run_fl.evaluate_all，经 fl.read_truth）。

## 配置（逐项从 HS 的记录读来比对）

- 修复：run_fl.repair_one 经 run_fx.RepairWithFuse 建的 RepairConfig(eps = .05)，wall_seconds 1200（保险丝），其余是 RepairConfig 的默认值；与 R1 每个 repair.json 的 config 逐键相同。
- 证书：配置 C（delta 0、max_depth 48、max_boxes 255、tile 65536，CPU FP64），与 R1 repair.json 的 certificate_config 逐键相同。
- 评测：HS 的 evaluate_repair（同一修复前场的 taper、修复后场在 α = 1 的证书、experiments/d0/evaluate.py 的 seg35 / seg4 / SDlogJ / HD95）。
- 环境：子进程的环境变量照 HS 的单元（NUMBA_NUM_THREADS 8，BLAS 单线程，PYTHONPATH = 冻结树:检出）；修复子进程超时 1800 s（HS 的 RuntimeMaxSec），评测 3 h。

## 代码

- 运行提交 = HS 的提交 d5403e5 加本包两个文件（runs/20261125-rp4/run_rp4.py、plan.md），别的文件全是 HS 的 blob；冻结树是 eb808be。驱动开跑前核（git diff --name-status 只许这两个新增），每个子进程做完后再核一次它载入的每个模块文件（对 d5403e5 与 eb808be 的 blob），写进 code_check.json，不过就 STOP。
- 修复、证书、评测都调 HS 的函数（run_hs 的 run_fl 实例），只换 source_of_repair：修复前场永远从 hs_v1 读。

## 运行

- 一个单元 tag-rp4-queue：R2 的 19 对（HS 的顺序）→ R3 的 19 对 → 评测 R2 → 评测 R3，全部串行；每个修复是一个子进程。
- 失败即停：子进程非零退出、超时、没有 repair.json、代码或配置核对不过，都 STOP，不重试、不补跑。修复没过证书（status 不是 certified）不是 STOP，照记录；不跑退路（配置 C、恒等都不跑）。
- 结果根 /home/rmcfz/seq_vp_tag_results/rp4_v1/（r2、r3）；hs_v1 只读。

## 报告

- runs/20261125-rp4/summarize_rp4.py 写 rp4_rows.csv（每对每次一行）与 rp4_summary.json；result.md 只写观察到的。
- 有任何一对没过证书或没有评测的那次重复，不报它的 Dice 均值（含失败对的均值不算）。
- 开发集单次重复，不进结果表；CPU 上有 v2 的单进程 nice 19 收尾，任务时钟可能略慢，result.md 写明。
