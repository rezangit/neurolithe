# Changelog

All notable changes to NeuroLithe are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions follow SemVer.

## [0.16.0] — 2026-12-11

Closes ROADMAP item 4 (document-subject graph links). Search stays free of
model calls; ingest makes one more chat call per new or changed document. No
migration. Documents stored before need `neurolithe link-subjects` once.

### Added

- **Document subjects.** Each new or changed feeder document's STM fact is
  linked (relation `about`) to the people, organizations, places and things
  it is about, named by the chat model from the document's title and
  summary. Names are cleaned (entity names only, one per entity key, no
  topics, at most 10) and recorded in the fact's payload as `subjects`.
  Documents about the same merchant, person, address or vehicle share a
  node, so the graph leg can reach them all, and every document hit of
  `query_memory` now lists its subjects as `connections` (before: none). A
  failed call never fails the ingest; the document is just left unlinked.
- **`[feeder] subjects`** (default true; no effect without a chat model).
- **`neurolithe link-subjects [--limit N]`**: link documents stored before
  0.16, or whose call failed. One model call per document (none for one
  without text), oldest first. Runs beside a server; a rerun picks up the
  rest.

### Measured

On a copy of a live workspace (198 document facts): `link-subjects` made 198
calls in about 4 minutes and 927 links (382 organizations, 292 people, 167
places, 80 things, 6 events). One call failed on a fact with empty text; such
facts are now skipped without a call.

71 queries naming a subject that two or more documents share (a merchant, a
person, an address, a vehicle), with the relevant documents taken as those
whose **full text** contains the name, `query_memory` top 10:

| | before | after |
|---|---|---|
| relevant documents found | 228 / 268 (85%) | 228 / 268 (85%) |
| subjects with all their documents found | 55 / 71 | 57 / 71 |
| document hits listing connections | 0 / 710 | 710 / 710 |
| median latency | 197 ms | 191 ms |

Three queries improved and two got worse. On name queries the keyword leg
already finds most documents, so recall is flat. What changed is that each
hit now carries its cluster's subjects. The relevance labels are biased
toward the keyword leg: a document that names the subject only in its full
text, not its summary, is never linked.

### Cost

- Ingest: one more chat call per new or changed document (input: title plus
  summary, at most 6,000 characters; output: a short JSON list). Redeliveries
  of unchanged content make none. No embedding calls.
- Search: unchanged. No model calls, same legs.

### Open limits

- Subjects come from the summary, so a name only in the full text isn't linked.
- Spelling variants stay separate nodes ("Strata Plan EPS 2652" and
  "EPS2652", transliterated names).
- The graph leg seeds an entity when half its name's words are in the query,
  so a generic word can pull in the wrong entity: "BFL Canada" also seeded
  "Statistics Canada", which pushed both BFL Canada documents out of the top
  10. This rule also serves dialogue recall, so it's unchanged here.

## [0.15.0] — 2026-12-11

Closes ROADMAP item 5 (title/heading-boosted ranking). Search stays free of
model calls; no ingest change, no migration, no re-ingest.

### Added

- **Title leg of search.** `query_memory` and `recall_ltm` fuse a further
  ranked list: the documents whose **title** carries the query's words, more
  of them first, then the shorter title. The title is a document leaf's name
  in `recall_ltm` and a document fact's first line (its summary's heading)
  in `query_memory`. Words are compared without case, stop-words or common
  endings. A document *about* the thing asked for now outranks one that
  only mentions it. Dialogue facts have no title and are never in the list,
  so conversation recall is unchanged by construction.
- **`[retrieval] title_weight`** (default 1.0, >= 0; 0 = off, the 0.14
  ranking).

### Measured

On a copy of a live workspace (192 documents, all hydrated into STM), 16
queries naming a document by what it is ("rental application", "Cactus
Club receipt", "speculation and vacancy tax declaration"):

| | title list off (0.14) | on |
|---|---|---|
| `recall_ltm`: wanted document first | 12 / 16 | 16 / 16 |
| `recall_ltm`: in the top 3 | 15 / 16 | 16 / 16 |
| `query_memory`: wanted document first | 13 / 16 | 16 / 16 |

No query got worse. The queries were written by looking at the titles, so
read this as "the boost works", not as a general accuracy figure.

### Cost

- No model or embedding call.
- `query_memory`: one more FTS read (at most 200 keyword matches, document
  facts only) when the query has keywords; `recall_ltm`: a primary-key read
  per keyword-only candidate. Median call time on that copy (debug build,
  including the query embedding): `query_memory` 209 → 236 ms, `recall_ltm`
  344 → 300 ms, within network noise.

## [0.14.0] — 2026-12-10

Closes ROADMAP item 6 (STM ↔ LTM hydration). Search is unchanged; no ingest
change, no migration, no re-ingest, no new model calls.

### Added

- **`hydrate` MCP tool.** Loads a long-term branch (`branch`, a concept path
  such as `home/repairs`, or `node_id`) into short-term memory, so
  `query_memory` finds its documents while the topic is in use. Its newest
  `limit` documents (default 25, at most 200; all depths) are loaded:
  - a document fact that had faded to archived is made active again, its
    vector copied back from the document's long-term leaf (archiving drops
    it);
  - an active one is reinforced, as a read does;
  - a document with no fact (one filed by `remember_document`, which writes
    the long-term store only) gets one made from its summary.

  Returns `{branch, node_id, documents, refreshed, revived, created,
  skipped}`. Hydrated facts decay as usual, so short-term memory stays
  small.
- **`[hydration] on_recall`** (default false): `recall_ltm` also hydrates
  the documents it returns.
- The `initialize` instructions mention `hydrate`.

### Measured

On a copy of a live workspace whose 192 document facts had all faded to
archived (192 documents, 82 under one branch): hydrating that branch with
the default limit revived 25 facts in 15 ms (debug build); the whole tree
(`root`, limit 200) brought all 192 back, each with its vector, in 40 ms.
Nothing in the search path changed, so the regression baseline is
unaffected by construction.

### Cost

- No model or embedding call: the vectors come from the long-term store.
- One short write transaction per document hydrated. With `on_recall` on,
  `recall_ltm` writes for its document hits; off (the default), it stays
  read-only.

## [0.13.0] — 2026-12-10

Closes ROADMAP item 7 (category-word questions). Search stays free of chat
model calls; no ingest change, no migration, no re-ingest.

### Added

- **Category leg of search.** A question that names a category ("What
  hobbies does Ana have?", "Which places has the family visited?", "What
  kinds of books does Theo read?", "What are Ana's hobbies?") and names a
  person, group or thing the graph knows gets a fourth ranked list in the
  fusion: the facts linked to what it names (and to a named group's
  members, "Ana's family" → "Ana's kids"), ordered by closeness to the
  category word alone. The facts that answer such a question name
  instances ("Ana took up pottery") and never the category word, so the
  query's own vector, dominated by the person, ranks them no higher than
  the rest of that person's facts. Other questions are not touched.
- **`[retrieval] category_weight`** (default 1.0; 0 = off): the list's
  weight. No MCP parameter.
- `neurolithe eval` gives each question its category word, and has the
  variants `category leg off`, `category weight 0.5` and `category weight 2`.

### Measured

On the labelled set, four stored extractions, configured vs leg off:
evidence turns in the top 10 96/92, 95/94, 94/94, 95/93 of 105; in the top
30 102/101, 103/103, 102/100, 101/101; questions with all evidence in the
top 10 48/48, 49/49, 49/50, 50/49 of 53; single-turn questions unchanged.
Weights 0.5 and 2 were no better than 1. With hash embeddings (no
synonyms) the leg is neutral (top 10 85 vs 86, top 30 98 vs 97). Not kept:
dropping a named person whose name lies inside a named group's ("Lena" in
"Lena's family") — no consistent effect.

### Cost

- One embedding call for a category word the first time a process sees it
  (kept in memory, up to 512 words); none for other questions. No chat
  model call.
- Search time on the labelled set: 6.5–7.6 ms per question, from
  5.6–6.0 ms (averaged over all 53 questions, about a quarter of which
  have a category word).

## [0.12.0] — 2026-12-09

Closes ROADMAP item 8 (capture poor results from real use). No change to
search, ingestion or placement; no new model calls outside
`neurolithe reports check` (one embedding call per replayed query).

### Added

- **`report_result` MCP tool**: records a poor `query_memory` /
  `recall_ltm` result (`wrong`, `missing`, `stale`) or a misfiled document
  (`placement`, `misfiled`): the query, what came back (`got`), and what
  should have — `expected` (a phrase every correct hit contains) and/or
  `data_id` (the right document); `branch` for a misfiled document.
  Returns `{id, open_reports}`; incomplete reports are refused.
- **`inspect` view `reports`** (`limit`, `offset`): `{open, resolved,
  reports}`, newest first, with each report's last replay.
- **`neurolithe reports list|add|check|resolve`**: `check` replays every
  report against the selected workspace (a query the way its tool runs it;
  a misfiled document by where it is filed now), records the outcome on
  the report, and exits 1 if any fails. Resolved reports keep being
  replayed, as a regression set drawn from real use.

### Changed

- **LTM schema v4** (automatic, with the usual pre-migration backup): a
  `result_reports` table. Reports are labels, not derived data: resets,
  `refile` and `grow` keep them. A 0.11 binary refuses a v4 store; to roll
  back, restore the automatic `ltm.sqlite.bak-v3-…` backup.
- The server's `initialize` instructions mention `report_result`.

## [0.11.0] — 2026-12-09

Closes ROADMAP item 3 (smart tree growth); marks item 1 (reference
resolver) done — originals are resolved by a companion document-store MCP
server, and NeuroLithe stays reference-returning. Growth is opt-in: nothing
changes until `neurolithe grow` runs or `[ltm.growth] auto = true`. No
migration (new `meta` keys only); no model calls in search, placement or
ingestion.

### Added

- **`neurolithe grow [--dry-run] [--list] [--cluster-distance <d>]`**:
  groups documents by meaning (average linkage over stored embeddings,
  mean-centred), names each group with the chat model, and creates grown
  concepts — a new top-level branch from loose documents (inbox, or filed
  beyond 0.9 × the cutoff), a sub-branch inside a branch of at least
  `split_at` documents — when placement would file at least `min_cluster`
  documents under it. A new concept within 1.3 × `merge_distance` of an
  existing branch nests under it. Then moves the documents, merges grown
  concepts within `merge_distance` and removes empty ones. Configured
  branches are never merged or removed. Idempotent; a dry run records the
  names so the real run reuses them.
- **`[ltm.growth]`**: `min_cluster` (4), `cluster_distance` (1.25),
  `split_at` (30), `merge_distance` (0.50 for `text-embedding-004`, else
  `placement_max_distance` × 0.45), `auto` (false).
- **`neurolithe eval-growth <set.json> [--cache] [--chat] [--cutoff]
  [--verbose]`**: holds each branch of a labelled set out in turn. On
  `eval/placement.json` (Claude + `text-embedding-004`): five of ten
  held-out branches recovered (money, health, vehicles, admin, travel; 32
  of 85 documents), no spurious branch.
- `ChatModel::describe_concept` (OpenAI, Gemini, Anthropic).

### Changed

- Grown concepts record their definition (`concept_definition:<id>` in
  `meta`); `reembed` and start-up re-embed them from it like configured
  branches. A hard reset removes them and the recorded drafts.

### Cost

- Per turn and per document: unchanged (growth runs only on demand or at
  start). Search latency unchanged.
- Per growth run: one chat call per group considered (at most a few
  hundred input tokens each: up to 12 document titles and short summaries)
  and 1 + examples embedding calls per named group. On the JARVIS store
  (192 documents): 6 chat and 35 embedding calls; a repeat run 0 chat calls.

## [0.10.0] — 2026-12-09

Closes ROADMAP item 2 (sharper concept placement). Long-term branches can
list example kinds of document, and a branch is matched by those as well as
its label, so documents stop piling into a branch whose short label happens
to resemble their boilerplate. Opt-in: with no `examples` in config,
placement is unchanged. No migration; no model calls in search or placement.

### Added

- **`[[ltm.spine]] examples`** (optional list of strings, default empty). A
  branch's match vector becomes the normalized mean of the embeddings of
  `name: description` and of each example. On the labelled set (85 invented
  documents, ten overlapping branches, `text-embedding-004`): nearest branch
  right for 73 of 85 documents instead of 66; right among the most
  confident 60% for 51 of 51 instead of 40 of 51; at 80%, 65 of 68 instead
  of 55 of 68. With examples, documents sit closer to branches: about
  `placement_max_distance = 1.00` replaces 1.10 for that model.
- **`neurolithe refile [--dry-run] [--list]`**: re-places every document
  filed under one branch from its stored embedding (no model calls), moving
  it to the branch placement now picks or to the inbox, and rolls the
  affected summaries up again. Brings branch vectors up to date first. Runs
  beside a server.
- **`neurolithe eval-placement <set.json> [--cache <file>] [--verbose]`**
  and `eval/placement.json` (written by `eval/placement_set.py`): scores
  placement variants by nearest-branch accuracy, largest branch, precision
  among the most confident 60% / 80%, and filed/right/inbox at fixed
  cutoffs. Its documents carry addresses and reference numbers like real
  summaries, the boilerplate that makes a residence-like branch a magnet.

### Changed

- A configured branch is re-embedded at start when its description or
  examples change; the text it was embedded from is kept in the LTM store's
  `meta` table. Before, an edited description never reached the vector.
  Stores from 0.9 and earlier have no record, so each configured branch is
  embedded once at the first start (one embedding call per label and per
  example; with no examples the vector is the same as before).
- `neurolithe reembed` now forgets those records, so the next start embeds
  each configured branch from its label and examples. Before, it embedded
  branches from `name: summary`, and a populated branch's summary is its
  rolled-up item list, not its description.

### Measured and not kept

Averaging a branch's filed documents into its vector (a centroid) feeds on
its own mistakes: on the labelled set one branch drew 47 of 85 documents
(weight 0.5). Centering document vectors on their mean, CSLS-style hub
correction, one text with the examples appended, and nearest-example
matching (75/85, but one vector per example) did no better than the mean
of the label and examples.

### Upgrade

No migration, backfill or re-ingest. To use it, add `examples` to your
`[[ltm.spine]]` branches, lower `placement_max_distance` (about 1.00 with
`text-embedding-004`), restart, then review and apply the re-filing:

```
neurolithe --workspace <name> refile --dry-run --list
neurolithe --workspace <name> refile
```

## [0.9.0] — 2026-12-09

Questions whose answer is spread over several turns find more of it: a
recall takes at most one fact per dialogue turn before taking a second, and
the extractor links facts to the events, places, titles and objects they
mention. Existing MCP calls and result fields are unchanged; the new config
keys are optional. No migration, backfill or re-ingest is needed.

### Changed

- **`[stm] fact_questions` defaults to false.** On two benchmark
  conversations stored questions made no measurable difference to answers
  and cost 13–15% of ingest time. The switch and the code path stay.
  Questions already stored are kept and still searched whatever the
  setting: they are part of their fact's vector and keyword index, and a
  fact that reinforces or refines one keeps them. Turning it off changes
  only what new turns store.
- **One fact per turn first.** `[retrieval] turn_cap` (default 1; 0 = the
  0.8 ranking) caps the facts a recall takes from one dialogue turn; it
  reads `[retrieval] pool_factor` × k candidates (default 3, 1–10) and fills
  any slots left with the capped facts, so it never returns fewer. On the
  labelled set, across four extractions, the top 10 then held every
  evidence turn of 48–50 of 53 questions (45–47 before; multi-turn 23–26 of
  28, before 21–22), single-turn questions unchanged, top 30 unchanged or
  one better. Facts without a source turn are never capped.
- **The extractor lists mid-level entities.** It is asked to list every
  place, event or outing, activity, title, owned or made object and pet a
  fact mentions, to reuse one name for the same event, and to read "we",
  "our family" and "the kids" as the speaker's. On the labelled set: 95–102
  entity nodes instead of 71–75, facts linked only to a speaker 38–47
  instead of 59–80 (of ~350). Retrieval did not measurably change with it.
  The system prompt grows by about 130 tokens per call (with questions off,
  the default, it is still shorter than 0.8's default).

### Added

- `neurolithe eval`: "all evidence found" split into single- and
  multi-turn questions, average distinct turns and context characters in
  the top k, search time per variant, the facts-per-entity distribution and
  facts linked only to a speaker; `--store <file>` keeps and reuses an
  ingested store (variants compared on one extraction without model calls);
  `--variants` filters the variants.
- The labelled set gains a long conversation (114 turns, 139 facts, 62 on
  one family) with eight questions whose evidence is 3–6 turns across
  sessions, and ten single-turn questions. `eval/long_conversation.py`
  writes it.

### Measured and not kept

Maximal marginal relevance on the candidate list, adding a top hit's best
same- or adjacent-turn fact, ranking a broad node's facts by query match
without the hub discount, and seeding the graph leg from the top 3 or 10
hits: none improved "all evidence found" (adding neighbours lowered it).

## [0.8.0] — 2026-12-08

The fact graph connects: facts about the same person, group or place land
on one node, and a question about a family reaches facts about its members.
Existing MCP calls keep working: new arguments and config keys are optional,
and connections only gain an optional `label`.

### Added

- **Known entities in extraction.** The extractor is shown up to
  `[stm] extraction_known_entities` (default 20, max 100, 0 = off) entity
  names already stored, those the turn plausibly names first, then the most
  connected, and told to reuse a listed name. Key folding stays as a second
  line of defence.
- **Groups.** A new entity type `group`. A group that belongs to someone
  links to its wider group ("Ana's younger kids" → "Ana's kids" → "Ana's
  family" → Ana); the graph leg crosses group links (not the owner link),
  so a question about Ana's family reaches facts about her kids. Links are
  made only by possessive owner, so two people's kids never share a node.
- **Fixed relations.** An edge's relation is one of about, did, attended,
  visited, made, owns, likes, dislikes, plans, located_in, member_of,
  works_at, with, related_to (plus `during` and `tagged`); the extractor's
  own wording is kept as the edge `label`, also returned on connections.
- `store_memory` takes optional `entities` (names or `{name, type}`) and
  `date` (`YYYY`, `YYYY-MM` or `YYYY-MM-DD`), and links to stored entities
  whose every name word its text contains (no model call).
- `[stm] fact_questions` (default true). Off: the extractor is not asked
  for questions, the fact alone is embedded, the questions index stays
  empty and `neurolithe enrich` does nothing.
- `neurolithe eval`: per-group scores (a question's optional `group`), the
  graph's shape, extractor input size, and modes seeding the graph leg from
  the top 3 and 10 hits. The labelled set gains a fourth conversation
  (family lists, a group vs its member, past dates said on Friday and on a
  weekend).

### Changed

- Only real things become entity nodes: no picture descriptions, abstract
  phrases ("family time") or restatements, in the prompt and in code.
- The extractor is told that the person being told is not a participant
  unless the message says so.
- A relative time phrase the turn and its context never said is not
  anchored (the fact keeps no dates rather than wrong ones).

### Fixed

- "This past weekend", "past week" and other "past" phrases resolve
  backwards: said on Friday 2023-10-20, "this past weekend" is 2023-10-14
  to 15 (it was 21 to 22). No past phrase resolves to a range after the day
  it was said.

### Migration

- STM schema v7 runs on open, without model calls: it removes entity nodes
  that are not real things (with their edges), maps relations to the fixed
  set keeping the old text as the label, removes duplicate edges, and adds
  group links for possessive groups. Facts are untouched. Reuse of known
  names and the stricter entity rules apply to facts extracted from now on;
  re-ingest to apply them to old dialogue.

## [0.7.0] — 2026-12-08

Facts are linked to what they are about, and recall can follow those links.
Existing MCP calls keep working: the new argument is optional and no result
field changed.

### Added

- **Fact graph.** Each fact links to shared nodes: the entities it mentions
  (type person, place, organization, event, activity, topic or thing; the
  relation stays free text) and the months, or years for a long range, of its
  resolved date. An entity is resolved by key, never by vector: case,
  articles, possessive `'s`, plurals and a few family synonyms fold ("Ana's
  kids" = "ana's children"; "mom" = "mother"). Document facts
  (`remember_document`, the Kafka feeder) link to their tags (a year tag to
  that year) and to their `ts` date. Edges record a `role` (the entity type,
  or `time`).
- **Graph leg.** STM recall ranks a third list, fused by RRF: facts linked
  to the entities and periods the query names ("July 2023", "last summer",
  "in May"). Each shared node is weighted by inverse degree, so a hub counts
  little. A graph-only fact ranks below one the other legs rank first.
  `[retrieval] graph_weight` (default 0.5, 0 = off), `graph_seed_hits`
  (default 0). `query_memory` takes an optional `graph` (boolean) to turn
  the graph leg off or on for one call.
- `neurolithe eval <set.json> [--extract] [--hash-embeddings] [--k …]
  [--verbose]`: a labelled retrieval set (`eval/retrieval.json`, written for
  this project) ingested into a temporary store, reporting evidence-turn
  coverage at each k with the graph leg off and on, plus ingest cost.
- More time expressions resolve: "last Fri"/"last Tues", "about five years
  ago", a few / several days, weeks, months or years ago, seasons (this /
  last / next summer, summer 2023), last / next <month>, earlier this week /
  month / year, and absolute dates (2020, May, May 2023, May 24, the end of
  March). The extractor now reports absolute expressions in `when` too.

### Changed

- The extractor keeps replies that state something about what they react
  to (a colour, what a picture shows, what an event is for), skipping only
  messages with no content of their own.
- Questions: 2–3 per fact, at least one at the level of the kind of thing
  the fact is (plan, hobby, preference, trait, reason, event…), none that
  would fit many unrelated facts. `neurolithe enrich` uses the same rule.
- The date annotation is returned with a fact but no longer embedded
  (ingest, `reembed`, `enrich`).
- Entities are no longer embedded: one embedding call per fact instead of
  one per fact plus one per relationship.
- "Earlier this week / month / year" ends on the day it was said.
- Prompt examples and tests use neutral names.

### Fixed

- A bare-year or numeric edge date (`valid_from: 2020`) no longer makes
  `query_memory` fail ("Invalid column type Integer"): edge dates are
  normalised to `YYYY-MM-DD` on write and read as text.
- Text after the model's JSON (a note, a second object) no longer fails an
  extraction.

### Upgrading

- The STM store migrates automatically on first open, with a backup (schema
  v6), with no model or embedding calls: stored edge dates are repaired,
  entity nodes with the same key merge (edges moved, duplicates dropped,
  entity vectors dropped), dated facts link to their periods, and document
  facts link to their tags.
- Facts stored before 0.7 keep the entities their extraction named (often
  fewer, and with no type) and their old questions. Re-ingesting
  conversations gives them the 0.7 extraction, at full extraction cost.

## [0.6.0] — 2026-12-08

Facts are findable by the questions they answer. Existing MCP calls keep
working: the new argument is optional and no result field changed.

### Added

- Fact extraction writes, in the same model call, 2–3 short questions each
  fact answers, with the earlier turns in view (a reply carries the question
  it replied to). They are stored in the fact's payload (`questions`),
  indexed by the keyword leg (a `questions` column of `fts_nodes`) and
  embedded with the fact (`"<fact> (Answers: <questions>)"`). Recall returns
  the fact text only.
- `store_memory` takes optional `questions` (up to 4 kept), indexed the same
  way.
- `neurolithe enrich`: gives facts stored before 0.6 their questions. One
  model call per stored dialogue turn (with its earlier turns), or per 20 facts
  that have none; support and relevance are left alone. Runs beside a live
  server; rerun to retry failed calls.

### Changed

- Relative times are no longer turned into dates by the model. The extractor
  keeps the expression as said and returns it in `when`; code anchors it to
  the turn's date and resolves the common forms (yesterday, N days/weeks/
  weekends/months/years ago, last/this/next week/weekend/month/year, last/next
  <weekday>): "… two weekends ago ("two weekends ago", said 2023-07-17 =
  2023-07-08 to 2023-07-09)." Others keep the phrase and date only. The
  payload records `when: {phrase, said, from, to}`.
- The extractor no longer stores speech acts ("Ana asked Ben about …") as
  facts; a question goes into the questions of the fact that answers it.
- `query_memory` defaults to `k = 30` (was 10); its schema advises 50+ for
  questions that combine several facts. `recall_ltm` keeps 10. The bus
  (`memory.query`) default is unchanged.
- A repeated fact (assimilated) picks up the new turn's questions; a refined
  fact keeps the old fact's questions with the new ones.
- `neurolithe reembed` embeds each fact with its questions.

### Upgrading

- The STM store migrates automatically on first open, with a backup (schema
  v5): the fact keyword index is rebuilt with the questions column. The
  migration logs how many facts have no questions.
- Old facts are found by their own words until you run `neurolithe enrich`
  once (needs the chat model). Re-ingesting conversations also works and gives
  anchored dates and no speech acts, at full extraction cost.

## [0.5.0] — 2026-12-07

Memory-quality fixes from a LoCoMo benchmark run. Existing MCP calls keep
working: every new argument is optional and every new result field is
omitted when unused.

### Added

- `push_dialogue` takes an optional `timestamp` (when the turn was said).
- Dialogue turns are searchable: each pushed turn is indexed by keyword and by
  meaning, and `query_memory` adds up to `dialogue_k` original turns after the
  facts (`source: "dialogue"`, `occurred_at`).
- `query_memory` takes optional `dialogue_k`, `ltm_k` (archive documents to
  add, `source: "document"`) and `max_distance` (drop hits farther than that;
  hits then report `distance`). An empty result can now mean "nothing
  relevant".
- `recall_ltm` hits carry `passage`: the part of the document's full text that
  best matches the query.
- Config: `[retrieval] dialogue_k` (5), `passage_chars` (600), `max_distance`
  (unset); `[stm] extraction_context_turns` (4), `merge_policy` (`"refine"`).

### Changed

- Fact extraction reads the turn's date and the session's previous turns, and
  writes self-contained facts with names and absolute dates. It extracts from
  the new turn only.
- A new fact close to an existing one replaces it only if it says everything
  the old one did (`merge_policy = "refine"`); otherwise both are kept.
  `"replace"` restores the old behaviour.
- Entity nodes are marked `kind: "entity"`: they are never search hits, never
  renamed and never merged with facts. They still appear in `connections`.
- Keyword search stems English words (Porter) in facts, dialogue and documents,
  and indexes only a fact's text and tags (no JSON keys or ids).

### Upgrading

- Stores migrate automatically on first open, with a backup (STM schema v4,
  LTM v3): the keyword indexes are rebuilt, legacy entity nodes are marked,
  old dialogue turns become keyword-searchable.
- To make old dialogue turns searchable by meaning, run `neurolithe reembed`
  once (the migration logs this when there are turns). New turns are indexed
  as they arrive.
- Facts extracted before 0.5 keep their wording; re-ingesting conversations is
  only needed to get context-aware, dated facts for them.

## [0.4.2] — 2026-10-18

### Fixed

- Kafka mode: the command consumer (`<group_id>-cmd`) no longer replays old
  commands. Before, a group without a committed offset (first start, a renamed
  group, or offsets the broker expired) read `memory.command` from the
  beginning, so an old `reset_soft`, `forget` or `remember` could run again
  against the current memory. Now, before joining, such a group starts at the
  end of the topic and commits that position, so a later restart still applies
  the commands sent while the daemon was down. A group that already has
  committed offsets is left as it is. The startup log names the command group
  and where each partition starts. If the topic doesn't exist yet, or the
  position can't be read, a warning is logged and the daemon starts anyway.

### Documentation

- Corrected the 0.4.0 notes: a redelivered pre-0.4.0 document is fully
  reprocessed once (summary, embedding, placement and STM fact), not only
  given its full text. Thanks to the user report.

### Added

- An "Operating and upgrading" section in the Kafka docs covers consumer
  groups, topics and keying, test instances, post-start checks and rollback.
  Kafka mode was tested against a real broker: ingest, duplicates, changed and
  deleted documents, crashes and SIGTERM mid-burst, poison messages, hard
  reset, a rebalance, and an upgrade from 0.3.0 with rollback.

## [0.4.1] — 2026-10-17

### Changed

- New `[retrieval]` defaults: `rrf_k = 5` (was 60) and `keyword_weight = 1.05`
  (was 1.0), for both `query_memory` and `recall_ltm`. In our retrieval
  evaluation a small `rrf_k` ranked better on every search path. The slightly
  higher keyword weight stops the two lists' top hits from tying exactly
  (ties always went to the vector hit), which had cost rank-1 precision.
  To keep 0.4.0's ranking, set `rrf_k = 60` and `keyword_weight = 1.0`.

## [0.4.0] — 2026-10-17

**Better search.** `query_memory` and `recall_ltm` rank results by
reciprocal rank fusion (RRF) of meaning-based and keyword matches, and
`recall_ltm` searches a document's full text instead of its first ~1,000
characters. Expect a different result order after upgrading.

**Breaking**: the eight inspection tools are merged into one `inspect` tool.

### Upgrading from 0.3.x

Replace calls to the old inspection tools with `inspect` and a `view`:

| Old tool | `inspect` view | Argument changes |
|---|---|---|
| `memory_stats` | `stats` | |
| `health` | `health` | |
| `stm_list` | `stm` | |
| `ltm_map` | `ltm_map` | |
| `inspect_node` | `node` | |
| `subtree` | `subtree` | `node` is now `id` |
| `trace_dataId` | `trace` | `dataId` is now `data_id` |
| `placement_debug` | `placement` | |

The old names now return an "unknown tool" error. Prompts or agent
instructions that mention them need updating.

`llm.provider = "vertex"` is now rejected at startup, because Vertex only
computes embeddings here. Set `llm.provider` to `none` or a chat provider,
and use `llm.embedding_provider = "vertex"` for Vertex embeddings.

Both stores migrate on first start, each with the usual backup first. STM
moves to schema v3, which adds indexes only. LTM moves to schema v2, which
adds a full-text index of documents. LTM never stored a document's full text
before, so existing documents are indexed by their title and summary only.
To make one searchable by its full text, send it again with
`remember_document` and the same `data_id` (or re-send its Kafka event).

Kafka mode: documents stored by 0.3.x have no content fingerprint, so the
first redelivery of each one after the upgrade is not recognised as a
duplicate. That includes a replay of the documents topic with a new
`group_id`. Each such document is reprocessed once, as if it had changed:
- it is summarised again (a chat-model call, if one is configured) and
  embedded again;
- it is filed again under the current placement rules, so it may move to
  another branch;
- its STM fact is replaced by a fresh one, which resets that fact's decay
  and relevance, makes it active again if it had been archived, and drops
  graph links other facts had to it.

After that, redeliveries of the same content are free. Budget for one full
ingest per old document if you replay the topic.

Both migrations are one-way: 0.3.x refuses the new stores, so to go back,
restore both backups made at migration.

### Changed

- `query_memory` ranks by RRF instead of adding vector distance to the
  keyword score. Before, any keyword match outranked every meaning-based
  match. English stop-words are left out of the keyword query, unless the
  query is nothing but stop-words.
- `query_memory` honours `k` up to 100; it was silently capped at 10.
- `recall_ltm` ranks by RRF of meaning-based search and a keyword search over
  each document's full text. Hits found only by keyword still report their
  real vector `distance`.
- `workspace_export` includes each document's full text.
- The MCP server is built on the official Rust SDK, `rmcp`. It negotiates
  protocol versions up to 2025-11-25. Clients on 2025-06-18 or later also
  receive `structuredContent` alongside the unchanged text result; arrays are
  wrapped as `{"items": [...]}`.
- Every tool carries a `title` and annotations: `readOnlyHint`,
  `destructiveHint` (on `workspace_delete`), `idempotentHint` and
  `openWorldHint`. `query_memory` is not marked read-only, because reading a
  fact reinforces it.
- With `[mcp] allow_workspace_switch = false`, `workspace_switch`,
  `workspace_create` and `workspace_delete` are no longer listed. Calling one
  still returns an explanatory error.
- `initialize` must include `capabilities` and `clientInfo`, as the spec
  requires. Malformed params get a -32602 error.
- A request sent before `initialize` (other than `ping`) is rejected with a
  -32602 error instead of being answered.
- `tools/call` with non-object `arguments` is a JSON-RPC -32602 error instead
  of an `isError` tool result.
- Shutdown waits for tool calls in flight. At stdin EOF, every accepted call
  finishes and is answered before the server exits (up to 300 s); a call the
  client cancelled gets no answer but still finishes its work. On SIGTERM or
  SIGINT, the running call gets up to 8 s, and calls not yet started get a
  "shutting down" `isError` result.
- A request that reuses the id of a request still in flight is rejected with
  a -32600 error.
- Default logging shows the MCP SDK's (`rmcp`) messages only at `warn` and
  above. An explicit `RUST_LOG` or a `[log] level` that names `rmcp`
  overrides this.
- `inspect` with `view: "node"` or `"subtree"` returns an error for an unknown
  id instead of a `null` result. An argument that belongs to another view is
  rejected.
- A stored vector whose byte length isn't a multiple of 4 is reported as
  corrupt instead of being silently truncated.
- The STM decay sweep runs in batches of 500 facts, each in its own
  transaction, instead of one pass over every fact.
- Without a chat model, the startup warning says fact extraction and
  compression "are skipped" (it said "will fail"; they were already skipped).

### Performance

- STM schema v3 adds indexes on graph edges and on `dataId`. Graph expansion
  in `query_memory`, subject lookups and `dataId` upserts no longer scan
  whole tables.

### Added

- A `[retrieval]` config section tunes the ranking of both stores:
  `rrf_k` (default 60), `vector_weight` and `keyword_weight` (1.0 each;
  see 0.4.1 for the current defaults),
  `leg_k_factor` (4), `fts_stopwords` (true) and `include_scores` (false).
  Invalid values and unknown keys are rejected at startup.
- With `[retrieval] include_scores = true`, `query_memory` and `recall_ltm`
  hits carry their fused `score`.
- `[ltm] placement_min_margin`: file a document only if its nearest concept
  beats the runner-up by at least this distance, otherwise send it to the
  inbox. The default is `0` (off) for every model.
- `inspect` with `view: "placement"` reports, per probe, the runner-up concept
  and its distance, the margin, and the placement `decision` under the current
  settings. The thresholds now include `placement_min_margin`.
- `neurolithe tools [--markdown|--json]` prints the tool reference from the
  same registry the server uses. `docs/src/mcp/tools.md` is generated from it.

### Removed

- Unused dependencies `thiserror` and `libsqlite3-sys` (direct); the `config`
  crate is built with TOML support only.

### Fixed

- The root of the LTM tree is no longer a placement target. Documents that
  were filed directly under `root` now go to a real branch or to the inbox,
  and `inspect`'s placement probes no longer report `root` as the nearest
  concept.
- `query_memory` with no searchable words (for example just `?`) returned a
  SQLite error. It now returns vector-only results.
- A relevance boost made while the decay sweep was running could be
  overwritten by the sweep.
- `forget` removes a document's stored full text too, even when the
  document was never filed.
- Kafka ingest is idempotent. Document events upsert by `data_id`: a
  redelivered event adds nothing, and a changed event replaces the stored
  version in both stores instead of adding a second LTM leaf and STM fact. A
  crash between the two stores' writes is repaired when the event is
  redelivered. Documents stored before 0.4.0 carry no content fingerprint,
  so the first redelivery of each one after the upgrade (for example a
  replay with a new `group_id`) fully reprocesses it once; see *Upgrading
  from 0.3.x*.
- The Kafka documents feeder commits an offset only once the message is
  written or forwarded to `dlq`/`parking`. A failed forward is retried instead
  of skipped, and shutdown no longer commits a message that wasn't handled.
- A hard reset commits the feeder's rewind straight away, so a restart before
  the replay's first commit no longer resumes at the old position (leaving the
  wiped stores unfilled).
- Removing an old LTM leaf (on update or forget) rewrites its parent's summary
  in the same transaction, so a crash can't leave the parent listing a
  document that is gone.

## [0.3.0] — 2026-09-24

A clean standalone product: one user, isolated **workspaces**, **local
embeddings with no API key**, a proper home directory, versioned stores, and no
JARVIS-specific coupling. **Breaking**: config location, store layout, and the
MCP tool surface all change. See *Upgrading* below.

### Upgrading from 0.2.x

1. `cargo install --path .` (the prebuilt-binary installers are retired), then
   `neurolithe init`. This writes `~/.neurolithe/neurolithe.toml`, downloads the
   local embedding model (~130 MB, once), and prints an MCP client snippet.
2. Bring an old store over with
   `neurolithe workspace import <name> --stm <old-stm.sqlite> --ltm <old-ltm.sqlite>`.
   The source files are left untouched and a backup is taken before migrating.
   All old tenants are merged into the workspace.
3. If the old store was embedded with a different model, run
   `neurolithe reembed --workspace <name>`.
4. Update MCP client configs to the snippet `init` prints (`args: ["mcp", …]`).
   `tenant_id` arguments, `delete_tenant` and `export_tenant` are gone.

### Added

- **Workspaces**: fully separate STM+LTM store pairs under
  `<home>/workspaces/<name>/`.
  - Select one with `--workspace`, `NEUROLITHE_WORKSPACE` or config.
  - MCP tools: `workspace_current/list/create/switch/export/delete`. Delete
    requires `confirm` and refuses the active workspace; switching can be
    disabled with `[mcp] allow_workspace_switch`.
  - CLI: `neurolithe workspace list|create|delete|export|backup|import`.
    Backups use timestamped `VACUUM INTO`.
- **Local embeddings by default** (`local-embeddings` feature, on by default):
  fastembed `bge-small-en-v1.5` (384-d). The model is cached in
  `<home>/models` and works offline after the first download.
- **The chat LLM is optional** (`provider = "none"`). Memory still stores and
  searches without it; `push_dialogue` reports `learning_error: "LLM not
  configured"`.
- **`remember_document`** MCP tool, so long-term memory works in standalone
  mode: summarize (or excerpt), embed, place in the concept tree, upsert by
  `data_id`.
- **`neurolithe init`** and **`neurolithe reembed`**.
- **Store metadata and migrations**: each store records its schema version
  and embedding model/dimension.
  - An automatic backup is taken before any migration.
  - A store built with a different embedder, a newer schema, or of the wrong
    kind (STM vs LTM) is refused.
- **Configurable concept spine** via `[[ltm.spine]]`. The default is
  `notes` / `documents` / `inbox`.
- **Kafka mode is a generic optional tool**:
  - `[kafka.topics]` sets topic names.
  - `[kafka.client]` passes settings through to librdkafka (SASL/TLS).
  - Documents carry their text in the event.
- **Structured logging** via `tracing`, to stderr only. The level comes from
  `RUST_LOG`, then `[log] level`.
- **Graceful shutdown** on SIGINT/SIGTERM in both modes, with a WAL
  checkpoint. The daemon also drains its Kafka loops, commits and flushes.
- **Configurable distance thresholds**: `[ltm] placement_max_distance`, `[stm] assimilation_threshold` and `[stm] accommodation_threshold`, with per-embedding-model defaults (`bge-small-en-v1.5`, `text-embedding-004`) and a warned fallback for other models. `placement_debug` now returns `{thresholds, probes}` and shows where each value came from.

### Changed

- **Home directory**: config comes from `--home` / `NEUROLITHE_HOME` /
  `~/.neurolithe`, and `--config` / `NEUROLITHE_CONFIG`. `.env` is read only
  from the home dir. The current working directory is never read, so a cloned
  repo can no longer redirect your API key. Created dirs are 0700 and files
  0600.
- **Store paths and dimensions are no longer configured**: they come from the
  workspace and the embedder. Stale `path` / `vector_dimension` keys are
  ignored with a warning.
- **MCP startup never blocks on the embedder**: `initialize`, `tools/list`
  and `ping` answer immediately while the workspace opens.
- **Hard reset over Kafka** is disabled unless `NEUROLITHE_RESET_TOKEN` is set
  to at least 16 characters, and it is compared in constant time.
- **Build image** moved to Debian trixie. The ONNX Runtime prebuilt needs
  glibc ≥ 2.38 and GCC 14.
- **sqlite-vec** upgraded to 0.1.9.

### Removed

- Tenancy on the MCP and Kafka surfaces (`tenant_id`, `delete_tenant`,
  `export_tenant`).
- The Pithos archive client and `[pithos]` config.
- The hard-coded personal-life spine, private LAN/GCP defaults and
  host-specific compose paths.
- The `install.sh` / `install.ps1` binary installers.

## [0.2.1] — 2026-09-23 (not tagged; ships as part of 0.3.0)

Correctness and hardening from the 2026-09 multi-discipline review.
Phase 0 (safety net) + Phase 1 (make it correct).

### Fixed

- **`push_dialogue` never learned anything.** Extracted facts were stored under a
  placeholder episode id `0`, failed the foreign key, and the error was discarded.
  Facts now persist. An extraction failure no longer fails the call; it is reported
  as `learning_error` on a successful context window, so a retry does not duplicate
  the turn.
- **Conflict resolver corrupted memories.** A "modify" replaced a node's text but
  kept its old embedding and dropped payload keys such as `dataId`. It now
  re-embeds, preserves payload, unions tags, and never merges nodes with different
  `dataId`s. `assimilation_threshold` is now used.
- **`delete_tenant` failed for any tenant with graph edges** (FK error). It now
  deletes edges, vectors, nodes, episodes and CCL registry rows in one
  transaction. It also **requires** `tenant_id` plus a matching `confirm`
  instead of defaulting to the `jarvis` tenant.
- **MCP clients saw every tool failure as success.** Tool results now carry
  `isError` (camelCase) as the spec requires. An unknown tool is a JSON-RPC
  `-32602` error.
- **Search ignored `k` and could return nothing.** The hard-coded `LIMIT 5` is
  gone, filters run before the limit, zero-vector anchors and archived nodes are
  kept out of the vector index (existing stores are cleaned on startup), and LTM
  recall returns the top-k hits instead of one.
- **"database is locked" with several processes.** `busy_timeout` is set before
  WAL, write transactions begin `IMMEDIATE`, and store open retries briefly.
- The Anthropic JSON extraction could panic, and a zero half-life produced NaN.

### Changed

- **Every LLM call has timeouts** via one shared HTTP client
  (`llm.request_timeout_secs`, default 120).
- **No more `dummy_key`.** A missing key logs a startup warning, and LLM tools
  return "LLM not configured: …".
- **Config is validated at load** and every problem is reported at once.
- **MCP:**
  - Supports `ping`, advertises `listChanged: false` and negotiates the protocol version.
  - Validates and clamps tool arguments.
  - Caps sizes: message 64 KiB, fact 16 KiB, query 4 KiB, line 4 MiB.
  - Tool schemas declare all accepted params and include read-only/destructive hints.
- **Sessions are keyed by (tenant, session)**, with LRU (256) and idle-TTL (6 h)
  eviction. Each extraction is capped at 32 facts and 32 relationships.
- **Secrets:**
  - The Gemini key is sent in the `x-goog-api-key` header, not the URL.
  - `provider = "custom"` only reads `NEUROLITHE_API_KEY`.
  - Errors are stripped of URLs and upstream bodies are truncated.

### Added

- `scripts/check.sh`: local quality gate (fmt, clippy `-D warnings`, tests on
  default and `kafka` features), with an optional `scripts/pre-commit` hook.
  `scripts/cargo.sh` runs cargo in Docker when no local toolchain exists.
- End-to-end MCP STDIO tests (`tests/`) driving the real binary against an
  in-process fake LLM, including regression tests tagged by issue ID.
- `rust-toolchain.toml` (1.94.1) and a generic `neurolithe.example.toml`. The
  private `neurolithe.toml` is no longer tracked.

### Removed

- The dead CI badge.

## [0.2.0] — 2026-07-10

A reliability release driven by real-world MCP testing: search actually works
now, and NeuroLithe is **standalone by default** — install the binary, run
`neurolithe mcp`, and its MCP server is ready with no Kafka or broker.

### Changed

- **Standalone by default; Kafka is opt-in.** The default build is just the
  embedded stores + the MCP server — **no `rdkafka`/librdkafka**, so it compiles
  and installs cleanly on every platform (fixing the release build that failed on
  the Kafka dependency, and restoring the prebuilt **Windows** binary). The full
  JARVIS daemon (feeder + `memory.command`/`memory.query` + metrics) is now
  behind a `kafka` cargo feature (`cargo build --release --features kafka`); the
  Docker image enables it. `neurolithe mcp` is the standalone entry point.

### Fixed

- **`query_memory` results carried no `data_id` (round 2).** Search hits now
  include the archive `data_id` (both the MCP `MemoryResult` and the bus
  `StmEntry`), so an agent goes straight from a hit to fetching the source
  instead of a second `stm_list` scan — closing the search → trace → fetch loop.
- **Ranking ignored match quality (round 2).** Results were ordered by decay
  `relevance_score`, so once reads reinforced several facts to 1.0 the best hit
  no longer ranked first (a reinforced but weaker keyword match outranked a
  stronger one). Now ranked by the hybrid vector+keyword score — direct matches
  first, graph neighbours after, relevance only as a tiebreak.
- **`query_memory` returned nothing over MCP (tenant mismatch).** The feeder
  ingests under tenant `jarvis`, but the MCP door defaulted queries to `default`,
  so the tenant filter dropped every row. The MCP door now routes through the
  **same `QueryService`** as the `memory.query` bus door and both default to one
  shared `DEFAULT_TENANT` constant, so they can't drift again.
- **Hybrid keyword search failed to zero.** The raw query was passed straight to
  FTS5 (implicit-AND; syntax error on punctuation). It's now sanitized into an
  OR of quoted terms, so search degrades to keyword-any instead of erroring or
  over-matching; the keyword leg is skipped (vector-only) when there are no terms.
- **Document summaries truncated ~2,500 chars.** Anthropic `compress_context`
  capped output at 1024 tokens; raised to 8192 so long-document summaries
  complete instead of cutting off mid-word.
- **Every document landed in the inbox.** The spine was seeded with no
  embeddings, so placement could never match a concept. The daemon now embeds
  each concept from its curated identity at startup, and seeding is **additive**
  with generic personal-life branches (health, home, vehicles, insurance,
  family, admin, …). The placement distance threshold was then **tuned from
  measured data** (new `placement_debug` CT-scan tool): real document→concept
  distances cluster ~1.05 (cosine ~0.4) for normalized `text-embedding-004`, so
  the threshold is 1.10 — earlier guesses (0.5, 0.85) sat below the whole
  distribution and filed 100% to the inbox.
- **Inbox gardener.** A startup pass re-homes inbox documents that now match a
  concept, using their **stored** embeddings — so a threshold change or a new
  branch re-files existing docs with **no replay and no LLM calls** (idempotent;
  the ambiguous tail stays in the inbox). Also exposed as `garden_inbox`.
- **Hard reset silently re-broke placement.** `hard_reset` re-seeds the spine but
  seeding leaves concepts un-embedded, so a post-reset replay filed everything
  back into the inbox. The command consumer now **re-embeds the spine after a
  hard reset** (before rewinding the feeder), so a reset → replay rebuilds a
  correctly-filed tree.
- **Personal data removed.** The seed root node is renamed from a personal name
  to the generic `"root"`, and all test fixtures use fictional data — the crate
  is reusable and carries no PII (it is a public repository).
- **Rolling summaries were degenerate.** A container's summary was one child's
  truncated text (which propagated to the root). Container summaries now describe
  the collection (`"N items: title; title; …"`).

### Added

- **`placement_debug` CT-scan tool** — reports, for a sample of document leaves, the distance to their nearest concept, so the placement threshold can be tuned to real embedding distances instead of guessed.
- **`recall_ltm` MCP tool** — reference-returning search of the permanent archive
  (dataId + provenance + ancestor concepts), the primary way to find a document.
- **Leaf titles + `ingested_at`** — leaves get a human title from the summary's
  first line (not the raw dataId), and `provenance.ingested_at` is populated from
  the leaf's creation time.
- **CT-scan ergonomics** — `stm_list` gains `offset` pagination and a `contains`
  substring filter; `inspect_node` pages children/leaves (`child_limit`/
  `child_offset`), caps summaries (`summary_max_chars`), and reports
  `child_count`/`leaf_count`. `feeder_lag: -1` is documented as "unknown".

## [0.1.2] — 2026-07-03

A large release: NeuroLithe grows from a single decaying store into a **dual
memory** brain (decaying STM + permanent LTM), gains a **daemon** mode with a
Kafka-native memory API, and a **connected working-memory graph** so an agent
can reconstruct what it just did.

### Added

- **V2 dual-memory architecture** — two independent SQLite stores: a decaying
  **STM** fact engine and a permanent, non-decaying **LTM** knowledge tree
  (concept hierarchy with document leaves). The forgetting curve can never touch
  LTM. Each store locks its own vector dimension at init.
- **Daemon run mode** — `neurolithe daemon`: a Kafka feeder consumes
  `document.completed` and dual-writes each item into STM + LTM; a **bus memory
  API** answers `memory.query` → `memory.result` and applies `memory.command`
  (remember / forget / soft+hard reset); a `memory.metrics` snapshot + read-only
  introspection tools give a "CT scan" of the brain. Dockerized
  (`docker-compose.yml`).
- **Working memory (situational awareness)** — a connected **session graph**:
  the agent's recent *turns* linked by `about` edges to the documents/entities
  they touched, with a **focus** so follow-ups ("what is *its* id?") resolve
  from context. New `working` CCL with its own short half-life; recency-first
  recall.
- **Configurable, splittable LLM** — chat and embeddings can use different
  providers: OpenAI, Google (Gemini / Vertex AI `text-embedding-004`), Anthropic
  Claude, or fully local/offline via Ollama (`nomic-embed-text`).
- **Reference-returning LTM recall** — results carry `dataId` + provenance so the
  caller can fetch originals.
- `CHANGELOG.md`.

### Changed

- STM and LTM are now **distinct regimes** (previously STM "compressed into"
  LTM). LTM is permanent; STM decays.
- **Decay is real-elapsed and per-layer** — a note decays by its true age since
  last touched (not a fixed one-day-per-sweep pass); reads reset the clock. A
  sweep or restart no longer wipes freshly-written memory. `working` notes fade
  in minutes–hours, durable facts over days.
- The **working-memory map is pure context recency** (no vector search) —
  semantic/knowledge recall stays behind the explicit `memory.query` tool.
- **MCP config must pass `args: ["mcp"]`.** Running the binary with no subcommand
  now starts the **daemon**.

### Fixed

- **Installers** wrote a V1 config (`[database]`, fixed 1536 dim) that mismatched
  the V2 stores' dimension → now write valid `[stm]` / `[ltm]` sections.
- **Install one-liner** pointed at a nonexistent `main` branch (404) → `master`.
- LTM recall could return empty (documents indexed in a separate `vec_leaves`
  table now searched on recall).
- `stm_map` semantic enrichment dredged unrelated documents/other threads into
  the situational map → scoped out.

## [0.1.1] — 2026-03-08

- Hybrid vector + FTS retrieval, adaptive forgetting curve, Cognitive Context
  Layers, MCP server over STDIO, one-line installers, release binaries.

## [0.1.0] — 2026-02-24

- First release.

[0.2.0]: https://github.com/rezangit/neurolithe/releases/tag/v0.2.0
[0.1.2]: https://github.com/rezangit/neurolithe/releases/tag/v0.1.2
[0.1.1]: https://github.com/rezangit/neurolithe/releases/tag/v0.1.1
[0.1.0]: https://github.com/rezangit/neurolithe/releases/tag/v0.1.0
