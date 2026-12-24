# Revise the milestone

Read {DIAGNOSIS_PATH} and change only {MILESTONE_PATH}. Follow section 9 of {META_MILESTONE_PATH} and {MILESTONES_TEMPLATE_PATH}. Preserve validated decisions and their IDs. Keep the dependency graph, phase order, gates and worked example consistent. Require a measured price for structural changes. Do not include source code, private identifiers or reference paths.

```
patch_class: additive | structural | split | kb-example
changed_entries: [<changed decision IDs>]
gate_contract: <payoff per affected gate>
patch: <summary of edits>
notes: <evidence and expected effect>
```
