# Implement one milestone decision

Read {MILESTONE_PATH}, {STATUS_JSONL} and {KB_READ_DIR}/index.md. Follow dependencies and phase order. In {WORKSPACE}, make one {LANGUAGE} change to {KERNEL_FILE}. Preserve the run signature, input constraints, output order, precision and device placement for every shape.

Never read or call the reference. Leave the judge, timing code, build configuration, milestone and trajectory untouched. The driver commits, submits jobs and scores results. Assess progress with paired {GATE_WINDOW} measurements. Submit each gate separately as M<k>-gate. Report only the change.

```
decision_id: <decision ID>
change: <specific implementation change>
files_touched: {KERNEL_FILE}
```

For a device question, write a self-contained probe in notes/ and return only `PROBE_REQUEST: notes/<name>.py`. When all decisions have been tried, return `EXHAUSTED: <reason>`.
