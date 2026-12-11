# NeuroLithe — Roadmap

Recommended features, captured from real-world MCP testing so they can be picked
up later. Ordered roughly by value. None are blocking; search + placement work
today.

Since 0.9.0 the work follows this list; the LoCoMo benchmark is a
regression check run once per release, not a target (see the 0.9.0 notes in
`CHANGELOG.md`).

## 1. Reference resolver (memory → original document) — ✅ done (outside this crate)

Resolved by a companion document-store MCP server that owns the originals
(`get_document` / `get_original` by `dataId`).
NeuroLithe stays reference-returning; no fetch capability in this crate.

<details><summary>Original note</summary>

Retrieval is **reference-returning**: `recall_ltm` / `query_memory` hand back a
`dataId` + provenance, but nothing in this crate can turn a `dataId` back into
the original bytes. Close the loop with a fetch surface so an agent can go
`search → dataId → read the source`.

- An optional `fetch` capability (e.g. read the artifact from a configured
  store / local path by `dataId`), or a companion document-store MCP server
  that owns the originals. Bonus: have the `inspect` tool's `trace` view include a ready-made
  fetch URI.

</details>

## 2. Sharper concept placement — ✅ done (0.10.0)

- **Richer concept vectors** — done in 0.10: `[[ltm.spine]] examples`; a
  branch is matched by the mean of its label's and its examples' embeddings.
  Averaging the branch's filed documents into a centroid was measured and
  rejected: it feeds on its own mistakes (one branch absorbed most documents
  on the labelled set). `neurolithe refile` re-places filed documents;
  `neurolithe eval-placement` scores placement on `eval/placement.json`.
- **Configurable threshold** — done in 0.3 (`[ltm] placement_max_distance`,
  plus `placement_min_margin`).
- Left open: the cutoff depends on whether a branch has examples (about 1.00
  with, 1.10 without, for `text-embedding-004`); a per-branch or
  self-calibrating cutoff would remove that choice.

## 3. Smart tree growth (AI-grown concepts) — ✅ done (0.11.0)

- `neurolithe grow`: spawns branches from groups of loose documents
  (inbox or barely filed), splits a full branch into sub-branches, merges
  near-identical grown concepts and removes empty ones. Groups come from
  average linkage on centred stored embeddings; the chat model names each
  group; a proposal is kept only if placement would file enough documents
  under it. `[ltm.growth] auto` runs it at daemon start.
- `neurolithe eval-growth` scores it on the labelled set (held-out branches).
- Left open: growth recovers about half of a missing branch's documents on
  the labelled set (five of ten branches; family, home, work, learning and
  insurance not recovered). Grouping on document embeddings separates
  branches only moderately (AUC 0.78 centred).

## 4. Document-subject graph links (cluster recall) — ✅ done (0.16.0)

`query_memory` hits came back with empty `connections` because feeder-ingested
document facts had no `about`/subject edges. Since 0.7, document facts link to
their tags (as topics) and their date (as a period). Since 0.16 a chat call
at ingest names the people, organizations, places and things each document is
about, and the fact links to them (`[feeder] subjects`, default on;
`neurolithe link-subjects` for older documents). Documents about the same
subject share a node, and every document hit lists its subjects.

- Left open: subjects come from the summary, so a name only in the full text
  isn't linked. Spelling variants stay separate nodes. The graph leg's
  half-the-words seeding lets a generic word ("Canada") seed the wrong
  entity. On name queries, recall was flat on a live copy (85% → 85%): the
  keyword leg already finds those.

## 5. Title/heading-boosted ranking — ✅ done (0.15.0)

Ranking is by hybrid vector+keyword score (direct matches first). A further
refinement: boost matches that hit a document's **title / first heading**, so the
canonical document outranks incidental mentions of the same terms.

Done: a title list joins the fusion in `query_memory` and `recall_ltm`
(`[retrieval] title_weight`, default 1.0): documents whose title (a leaf's
name; a document fact's first line) carries the query's words, more of them
first, then the shorter title. No model calls, no migration. Dialogue facts
have no title, so conversation recall is unchanged.

Open: the title is the distilled summary's heading, so a generic heading
("Receipt summary:") gives no lift; only the leaves and facts the vector and
keyword lists already found are considered (in `query_memory`, keyword
matches only).

## 6. STM ↔ LTM hydration — ✅ done (0.14.0)

When an agent focuses a branch, optionally pre-load that branch's summaries into
STM so fast recall covers the current topic (`hydrate(branch)`), with
a smart policy for what to pull and when.

Done: the `hydrate` MCP tool loads a branch's newest documents (all depths,
`limit`, default 25) into STM. A faded document fact is revived with its
vector copied back from the LTM leaf, an active one is reinforced, and a
document with no fact (filed by `remember_document`) gets one from its
summary. No model calls. `[hydration] on_recall` (default off) makes
`recall_ltm` hydrate the documents it returns. Hydrated facts decay as usual.

Open: concept summaries themselves are not loaded (only documents); the bus
query door (`memory.query`) has no hydrate operation; "newest" is filing
order, not use.

## 7. Category-word questions — ✅ done (0.13.0)

A question names a category; the facts name instances. The store holds
"Ana went kayaking in June", "Ana took a ceramics class" and "Ana joined a
chess club"; the question is "What hobbies has Ana tried?". No fact contains
"hobbies", so each ranks low and only some reach the top k. The 0.9
labelled set shows the same with "sports". It is a general weakness, and
it accounts for most multi-fact questions that still fail (their evidence
ranks between 30 and 100).

Directions, search staying free of model calls:

- the graph already types each entity: a category word in the query plus a
  named person could select that person's entities of the matching type
  and return one fact from each;
- or write a category (hypernym) label on the fact or entity at ingest, in
  the existing extraction call, and index it.

Placed after item 2 because it touches STM retrieval, which the benchmark
baseline guards; it does not block the other items.

**Done in 0.13.0** with the first direction, by vector rather than by entity
type: a category leg ranks the facts linked to what the question names by
closeness to the category word (one cached embedding; no model call, no
re-ingest). Types turned out too coarse: "kayaking" was linked only to
"Lena's kids", never to an activity entity. Open: the question has to name
someone, and a person who appears in most facts (the speaker) still brings
many off-topic facts that sit near a short category word; an ingest-time
category label (the second direction) remains an option if real use shows
misses.

## 8. Capture poor results from real use — ✅ done (0.12.0)

Real use is better evidence than the benchmark. Done as the
`report_result` MCP tool (query, what came back, what was expected — a
phrase or a `data_id`; or a misfiled document and its right branch), the
`inspect` view `reports`, and `neurolithe reports list|add|check|resolve`.
Reports stay in the workspace's own store rather than in
`eval/retrieval.json` / `eval/placement.json`, because real cases carry
private data; `reports check` replays them against the current memory, so
they act as a regression set drawn from actual use.

- Left open: a replay matches facts by the words of `expected`, not by
  meaning, so a correct fact worded differently fails; `reports list
  --json` is the starting point for turning a case into a synthetic eval
  entry by hand.
