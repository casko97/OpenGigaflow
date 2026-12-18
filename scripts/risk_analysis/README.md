# Risk replay analysis

Scripts behind the replay comparisons and the conflict analysis in [docs/risk/RESULTS.md](../../docs/risk/RESULTS.md).
They were written as working analysis code, not as a library: run them as below.

All of them read and write under `RISK_ANALYSIS_DIR` (default `experiments/risk_replays`), with recordings in
`$RISK_ANALYSIS_DIR/rec/<run>/`. `nmlib.py` compiles `near_miss.c` into `near_miss.so` on first use (needs `cc`).

| Script | What it does |
|---|---|
| `record.py` | Rolls a checkpoint out in the disturbed eval (dt 0.3 s, 400 steps, training disturbances) and keeps the raw replays |
| `compare.py` | Paired comparison of two runs on the same scenarios: crash types, close-call time, following gap, speeds, distance, with scenario-bootstrap CIs |
| `conflicts.py` | Conflict episodes (time to contact below a threshold): braking before onset, braking delay, time to contact at braking, escalation, hard braking, crash outcome |
| `nmlib.py`, `near_miss.c` | Replay loading and the time-to-contact and gap computations used by both |

## Usage

From the repository root, with the venv active and `RISK_ANALYSIS_DIR` exported:

```bash
# record 240 disturbed scenarios (about 3 min per model on a GPU, ~50 min on a busy CPU)
MODEL=<run dir>/final_model.pt python scripts/risk_analysis/record.py $RISK_ANALYSIS_DIR/rec/<run> 240 0 cuda

# compare two runs over seeds 1-3 (run names with %d for the seed)
cd scripts/risk_analysis
CT=risk_baseline_pretrained_2b_s%d CR=risk_fixed_state_value_pretrained_2b_w10_contact030_s%d python compare.py 1 2 3

# conflict analysis, 3 s threshold (default) or 2 s; per-run results are cached in $RISK_ANALYSIS_DIR/conf_cache
CT=... CR=... python conflicts.py 1 2 3
ENTER_TTC=2.0 CT=... CR=... python conflicts.py 1 2 3
```

`compare.py` labels its two columns "control" and "critic" whatever the runs are: the first is `CT`, the second
`CR`.
