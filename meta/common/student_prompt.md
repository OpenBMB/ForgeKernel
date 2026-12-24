# Implement one milestone decision

Read {MILESTONE_PATH}, the recorded decisions in {STATUS_JSONL}, and the target notes in {KB_READ_DIR}/index.md. Follow the milestone dependencies and phase order. Work in {WORKSPACE}. Implement one change in {KERNEL_FILE} using {LANGUAGE}. Preserve the run signature, input constraints, output order, precision and device placement across all shapes.

Do not read or call the reference. Do not edit the judge, timing code, build configuration, milestone or trajectory. The driver owns commits, job submission and scoring. Use the paired {GATE_WINDOW} measurements to judge progress. Submit each milestone gate separately as M<k>-gate. Report only what changed.

Return the following fields on separate lines.

```
decision_id: <decision ID>
change: <specific implementation change>
files_touched: {KERNEL_FILE}
```

For a device question, write a self-contained probe in notes/ and return only `PROBE_REQUEST: notes/<name>.py`. When all decisions have been tried, return `EXHAUSTED: <reason>`.
