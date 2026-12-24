# Diagnose the optimization gap

Read {MILESTONE_PATH}, {STATUS_JSONL}, {META_TRAJECTORY_PATH} and {KB_READ_DIR}/index.md. Compare the best correct iteration against {TARGET_MS} ms ({GATE_WINDOW}). Check each workload, paired readings, host overhead and observations for that candidate. Keep {ORACLE} private and use it only for analysis. Do not edit files.

If needed, return `PROBE_REQUEST: notes/<name>.py` on its own line. Otherwise fill in the fields below. Leave unavailable optional evidence blank. Reopen structural decisions only with a measured price.

```
target: <metric and value>
achieved: <iteration and measured value>
gap_pct: <percentage>
reachability: <evidence for the achievable floor>
curve_shape: <trajectory summary>
cause_class: G1 | G2 | G3 | G4 | G5 | R1 | R2 | INFEASIBLE
evidence: <specific measurements and observations>
deficient_locus: <decision ID or KB:interface>
locus_depth: foundation | upper | n/a
patch_kind: additive | structural | split | kb-example | none(student-noise)
reopen_price: <optional measured percentage and probe or KB citation>
phase_verdict: <close or continue:ID when requested>
patch_direction: <one change to test>
confidence: <level and reason>
```
