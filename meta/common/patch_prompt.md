# Revise the milestone

Read {DIAGNOSIS_PATH}. Edit only {MILESTONE_PATH} following section 9 of {META_MILESTONE_PATH} and {MILESTONES_TEMPLATE_PATH}. Preserve validated decisions and IDs. Keep dependencies, phase order, gates and the worked example consistent. Require a measured price for structural changes. Exclude source code, private identifiers and reference paths.

```
patch_class: additive | structural | split | kb-example
changed_entries: [<changed decision IDs>]
gate_contract: <payoff per affected gate>
patch: <summary of edits>
notes: <evidence and expected effect>
```
