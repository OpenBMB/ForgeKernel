# Audit the first milestone

Compare {MILESTONE_PATH} with the implementation in {KERNEL_FILE} and the source at {ORACLE}. Review the recorded trajectory in {STATUS_JSONL} and check correctness, paired {GATE_WINDOW} timing and available observations. Keep the source private. Do not edit files. Report missing evidence explicitly. Use OK only when the foundation agrees with the declared plan.

```
cause_class: OK | G1 | G2 | G3 | G4 | R1 | R2
evidence: <observations by iteration and workload>
deficient_locus: <decision ID or KB:interface, empty for OK>
reopen_price: <measured percentage and citation if reopening>
phase_verdict: <close or continue:ID when requested>
patch_direction: <recommended correction or reason for OK>
```
