# Tool: report_result

Records a poor result from real use, so it becomes a labelled case. Real
use is better evidence than a benchmark: each report says what was asked,
what came back and what should have come back, and `neurolithe reports
check` replays the reports against the memory as it is now.

Reports stay in the workspace's own long-term store (table
`result_reports`, LTM schema v4), so cases drawn from private data never
have to be copied into a shared eval file. They are labels, not derived
data: soft and hard resets, `refile` and `grow` leave them alone;
`workspace_export` and deleting the workspace include them.

## Arguments

| Name | Required | Meaning |
|---|---|---|
| `tool` | yes | `query_memory`, `recall_ltm`, or `placement` (a misfiled document) |
| `problem` | yes | `wrong` (a wrong hit ranked first), `missing` (the right one never came back), `stale` (an out-of-date fact came back), `misfiled` (placement only) |
| `query` | for `query_memory` / `recall_ltm` | the query as it was sent |
| `expected` | see below | a short phrase every correct hit contains (all its words must appear, in any order) |
| `data_id` | see below | the document a correct result returns, or the misfiled document |
| `branch` | for `placement` | the branch path the document belongs under, e.g. `garden/tools` |
| `got` | no | what came back instead |
| `note` | no | anything else worth knowing |

A `query_memory` or `recall_ltm` report needs `expected` and/or
`data_id`; when `data_id` is given, the replay looks for that document.
A `placement` report needs `data_id` and `branch`.

Returns `{id, open_reports}`. An incomplete report is refused with a
message naming what is missing.

## Example

```json
{
  "tool": "recall_ltm",
  "problem": "missing",
  "query": "garden spade receipt",
  "data_id": "doc_0193…",
  "got": "a pie recipe and a kitchen scale manual"
}
```

## Listing and replaying

- `inspect` with `view: "reports"` (`limit`, `offset`): `{open, resolved,
  reports}`, newest first, each with its last replay (`checked_at`,
  `passed`).
- `neurolithe reports list [--open] [--json]` — the same from the command
  line; `--json` is the form to keep or turn into an eval case.
- `neurolithe reports check [--open] [--id <n>] [--k <k>]` — replays each
  report: runs its query the way its tool does (one embedding call; a
  `query_memory` replay reinforces what it returns, like any read) and passes
  when a matching hit is in the top `k` (default: the tool's own, 30 facts
  or 10 documents); for a misfiled document, passes when the document is
  now filed under `branch`. Records the outcome on each report and exits 1
  when any replay fails. Resolved reports are replayed too, as a
  regression check.
- `neurolithe reports add --tool … --problem … [--query …] [--expected …]
  [--data-id …] [--branch …] [--got …] [--note …]` — record one by hand.
- `neurolithe reports resolve <id>` — mark one fixed (it stays, and `check`
  keeps replaying it).

All of these can run beside a server on the same workspace.
