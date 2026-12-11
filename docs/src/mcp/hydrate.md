# Tool: hydrate

Loads a branch of the long-term archive into short-term memory, so
`query_memory` finds its documents while an agent works on that topic.

Every document the feeder files gets a fact in short-term memory too. Like
any fact it fades: unused for a few weeks, it is archived and short-term
search no longer finds it, while the document stays in the long-term tree
for good. `hydrate` brings a branch's documents back.

## Arguments

| Name | Required | Meaning |
|---|---|---|
| `branch` | one of these two | the branch's concept path below the root, e.g. `home/repairs` (as the `inspect` `ltm_map` view shows it); `root` is the whole tree |
| `node_id` | one of these two | the branch's tree node id (from `inspect` or `recall_ltm`); a document leaf's id loads that document |
| `limit` | no | most documents to load, newest first (default 25, at most 200) |

See [`hydrate` in the tool reference](./tools.md#hydrate) for the limits and
annotations.

## Output

```json
{ "branch": "home/repairs", "node_id": 140, "documents": 31,
  "refreshed": 4, "revived": 21, "created": 0, "skipped": 0 }
```

- `documents`: documents under the branch, at every depth, before the limit.
- `refreshed`: facts that were active; they were reinforced, as a read does.
- `revived`: facts that had faded to archived; they are active again.
- `created`: documents with no fact, e.g. ones filed by
  `remember_document` (which writes the long-term store only); they get a
  fact made from the document's summary.
- `skipped`: documents with no stored vector, or nothing to write.

## Behavior

- Newest first means most recently filed: a document that was updated
  counts as filed when it was updated.
- No model is called. A document's long-term leaf keeps its embedding, the
  same vector the feeder wrote to short-term memory, and that vector is
  copied back. Both stores therefore have to use the same embedder, which
  the feeder already requires.
- A revived or reinforced fact starts with full relevance and then decays
  as usual (`[decay]`), so short-term memory stays small and a topic no
  longer in use fades again. Calling `hydrate` again only reinforces.
- With `[hydration] on_recall = true`, `recall_ltm` also loads the
  documents it returns (see [configuration](../configuration.md#hydration)).
