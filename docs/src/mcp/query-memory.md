# Tool: query_memory

Search **short-term** working memory for relevant context. Hybrid search
(vector + FTS5 keyword) plus 1-hop graph expansion, with optional temporal and
layer filters. For the permanent document archive, use
[`recall_ltm`](./recall-ltm.md).

## Input

See [`query_memory` in the tool reference](./tools.md#query_memory) for the arguments,
their limits and the tool's annotations.

## Output

A JSON array, best match first:

```json
[
  {
    "fact": "User lives in Berlin",
    "ccl": "reality",
    "last_updated": "2026-02-23T14:00:00",
    "connections": [
      { "relation": "LIVES_IN", "entity": "Berlin", "ccl": "reality",
        "valid_from": "2026-01-15", "valid_until": null }
    ],
    "data_id": "only present for facts that came from a document"
  },
  {
    "fact": "Ana: We went to the beach last Saturday.",
    "ccl": "reality",
    "last_updated": "2026-12-07 10:00:00",
    "connections": [],
    "source": "dialogue",
    "occurred_at": "2023-05-08T13:56:00"
  },
  {
    "fact": "Plumbing invoice: …replaced the kitchen sink trap on Tuesday…",
    "ccl": "reality",
    "last_updated": "2026-12-07 09:00:00",
    "connections": [],
    "data_id": "doc_plumb",
    "distance": 0.71,
    "source": "document"
  }
]
```

Optional fields:

- `source`: `"dialogue"` for an original dialogue turn, `"document"` for an
  archive document; absent for an extracted fact.
- `occurred_at`: when a dialogue turn was said (`push_dialogue`'s
  `timestamp`).
- `distance`: vector distance from the query (smaller is closer). Present when
  a `max_distance` is in force (argument or config) or scores are enabled, and
  always on document hits.
- `score`: the fused rank score, when `[retrieval] include_scores` is on.

Example call:

```json
{"query": "When did Ana go to the beach?", "dialogue_k": 5, "ltm_k": 2,
 "max_distance": 1.0}
```

## Behavior

- `k` defaults to 30. Facts are one sentence each; for a question that
  combines several facts (who, when and why; a list; a comparison), ask for
  50 or more.
- A fact is matched by its text and by the questions it answers (written at
  extraction, by `store_memory` callers, or by `neurolithe enrich`), in both
  the keyword and the vector leg. Only the fact text is returned.
- Direct hits are ranked by reciprocal rank fusion of up to three legs:
  vector, keyword, and the graph leg — facts linked to the people, places,
  things and periods ("July 2023", "last summer") the query names, weighted
  by how specific each shared node is (a person most facts mention counts
  little). A fact found only through the graph ranks below one the other
  two legs both rank first. `graph: false` turns the graph leg off for a
  call; `[retrieval] graph_weight` (default 0.5, 0 = off) sets its weight.
  Feeder documents link to their tags, their date and (since 0.16) the
  people, organizations, places and things they are about, so a query naming
  a merchant or a person reaches every document about it (see
  [Kafka Mode](../kafka.md#document-subjects)).
  A question that names a category ("What hobbies does Ana have?") adds a
  fourth leg: the facts about what it names, ranked by closeness to the
  category word (`[retrieval] category_weight`, default 1.0, 0 = off; one
  embedding call per new word).
  A title leg ranks the document facts whose first line (their summary's
  heading) carries the query's words, more of them first, so the document
  *about* something outranks one that only mentions it
  (`[retrieval] title_weight`, default 1.0, 0 = off; no model call).
  Dialogue facts have no title and are not in this leg.
  Their 1-hop neighbours follow, filling only slots the direct hits left
  free.
- Entity and period nodes (the people, places, things and months facts are
  linked to) are never hits; they appear in their facts' `connections`.
- Then up to `dialogue_k` original dialogue turns (default
  `[retrieval] dialogue_k`, 5), then up to `ltm_k` archive documents (default
  0), each with the passage of its text that best matches the query.
- `max_distance` (default `[retrieval] max_distance`, none) drops every hit
  farther than that from the query, so an empty array means nothing relevant
  is stored.
- Reading a fact reinforces it: its relevance resets and its decay clock
  restarts.
- Not read-only, because of that reinforcement (`readOnlyHint: false`,
  `destructiveHint: false`, `idempotentHint: true`).
