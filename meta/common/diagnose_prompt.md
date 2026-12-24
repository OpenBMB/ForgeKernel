# Diagnose the optimization gap

Read {MILESTONE_PATH}, {STATUS_JSONL}, {META_TRAJECTORY_PATH} and {KB_READ_DIR}/index.md. Compare the best correct iteration with the {GATE_WINDOW} target of {TARGET_MS} ms. Check each workload, paired readings, host overhead and any observations tied to the same candidate. Use {ORACLE} only for analysis. Keep the implementation private. Do not edit files during diagnosis.

Use a probe only if needed and return `PROBE_REQUEST: notes/<name>.py` on its own line. Otherwise return the following fields. Leave optional evidence empty when unavailable. Reopen a structural decision only with a measured price.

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
