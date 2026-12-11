# Configuration

## Where NeuroLithe looks

| What | Resolution order |
|---|---|
| Home directory | `--home <dir>` → `NEUROLITHE_HOME` → `~/.neurolithe` |
| Config file | `--config <file>` → `NEUROLITHE_CONFIG` → `<home>/neurolithe.toml` (optional) |
| API keys | the environment, then `<home>/.env` (variables already set win) |
| Workspace | `--workspace <name>` → `NEUROLITHE_WORKSPACE` → config `workspace` → `default` |

The current directory is never read for config, `.env` or data. Each workspace is
a separate memory whose two stores live in `<home>/workspaces/<name>/`.

`neurolithe init` writes a fully commented default config. Its source,
[`neurolithe.example.toml`](https://github.com/rezangit/neurolithe/blob/master/neurolithe.example.toml),
is the reference for every LLM and embedding option.

## Environment variables

Any config value can be overridden with `NEUROLITHE__<SECTION>__<KEY>`:

```bash
export NEUROLITHE__LLM__PROVIDER=gemini
export NEUROLITHE__KAFKA__BROKERS=broker.example:9093
```

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | Key for that provider |
| `NEUROLITHE_API_KEY` | Key for `custom` (OpenAI-compatible) endpoints; fallback for the others |
| `GOOGLE_APPLICATION_CREDENTIALS` | Service-account key file for the `vertex` embedder |
| `NEUROLITHE_RESET_TOKEN` | Kafka mode only: enables hard reset (≥16 characters) |

Keys are never read from `neurolithe.toml`.

## Logging

Logs go to **stderr only**, because stdout is the MCP transport and carries
nothing but JSON-RPC frames. The level is chosen in this order:

1. `RUST_LOG`, if set. It accepts full filter syntax, e.g.
   `RUST_LOG=neurolithe=debug,rdkafka=warn`.
2. `[log] level` in the config file.
3. `info`.

```toml
[log]
level = "debug"        # or e.g. "neurolithe=debug,warn"
```

## Shutdown

Both modes shut down gracefully on SIGINT (Ctrl-C) or SIGTERM (e.g. `docker stop`).

- **`neurolithe mcp`:** stops when stdin closes (the client exits) or on a
  signal. It then checkpoints the stores' WAL.
- **`neurolithe daemon`:** runs these steps in order:
  1. Stops the MCP session and the schedulers.
  2. Lets each Kafka loop finish its in-flight message and commit its offset
     (up to 8 s).
  3. Flushes the last metrics snapshot.
  4. Checkpoints the WAL.

  Give supervisors a stop grace period longer than that. The example
  `docker-compose.yml` uses `stop_grace_period: 15s`, because Docker's default is
  10 s.

## The long-term memory spine

The LTM tree starts from a small curated spine. New documents are filed under
the best-matching branch, or under `inbox` when nothing fits. The default spine is
`notes` + `documents` (+ the implicit `inbox`). You can replace it with your own
branches. `path` is `/`-separated under the root:

```toml
[[ltm.spine]]
path = "work/projects"
description = "Active projects: plans, decisions, status."
examples = ["project plan", "meeting notes with decisions", "weekly status report"]

[[ltm.spine]]
path = "health"
description = "Medical, dental, prescriptions, and wellness."
examples = ["doctor or clinic visit", "lab test results", "prescription from a pharmacy", "hospital bill"]
```

Seeding is additive: new branches are added to an existing tree, and existing
branches keep their documents. Describe each branch well, because the
description is what documents are matched against.

`examples` (optional, since 0.10) lists kinds of document the branch holds.
A branch is then matched by the mean of the embeddings of `name: description`
and of each example, instead of the short label alone. A short label is a
weak target: documents share boilerplate (addresses, account numbers,
contact lines), and a branch whose label resembles it, such as one about
the residence, pulls in documents that belong elsewhere. On the labelled set
(`eval/placement.json`, 85 invented documents over ten overlapping branches)
examples raised the share of documents whose nearest branch is right from
66 to 73 of 85, and the share right among the most confident 60% from 78% to
100%. Name what is specific to the branch ("lab test results"), not forms
every branch sees ("receipt", "invoice"): a generic example pulls generic
documents in.

Example-based vectors sit closer to documents, so set
[`placement_max_distance`](#distance-thresholds) lower once you add
examples: about `1.00` instead of `1.10` with `text-embedding-004` (on the
labelled set, 69 of 80 filed documents right at 1.00, against 73 of 85 at
1.10 with nothing left in the inbox). Check with `neurolithe refile
--dry-run --list`.

A branch is re-embedded at the next start whenever its description or
examples change in config (the text it was embedded from is recorded in the
store; a store from 0.9 or earlier embeds each configured branch once, one
embedding call per text). Documents already filed stay where they are until
you run `neurolithe refile`: it re-places every document from its stored
embedding (no model calls), moving it to the branch placement now picks or to
`inbox`; `--dry-run --list` shows what would move first. A document filed
under more than one branch is left alone. `neurolithe eval-placement
<set.json>` scores placement variants on a labelled set like
`eval/placement.json` (`--cache <file>` keeps the embeddings between runs).

With the generic default spine, placement is essentially "inbox": every
document is about equally far from `notes` and `documents`, so few are filed
under either. For filing to work, define descriptive `[[ltm.spine]]` branches,
each with a `description` of what belongs there. See also
[Distance thresholds](#distance-thresholds).

### Tree growth (since 0.11)

`neurolithe grow [--dry-run] [--list] [--cluster-distance <d>]` grows the
tree from the documents it holds. It groups documents by meaning (average
linkage over their stored embeddings, centred so shared boilerplate does
not count), and for each group of at least `min_cluster`:

- **new branch**: most of the group is in `inbox` or filed only barely
  (beyond 0.9 × `placement_max_distance` from its branch), or it spreads
  over several branches;
- **sub-branch**: at least 80% of the group sits under one branch that
  holds at least `split_at` documents, and the group is at most half of it.

The chat model names each group (one call: a name, a one-sentence
description and a few example kinds of document), and the new concept is
embedded like a configured branch with examples (one embedding call per
text). A proposal is kept only if placement — same cutoff and margin as
filing — would file at least `min_cluster` documents under it, and only if
it is not within `merge_distance` of an existing concept. A new top-level
concept within 1.3 × `merge_distance` of an existing branch is a part of
that branch and nests under it. Then the documents are moved, grown
concepts within `merge_distance` of each other are merged (into the fuller
one) and empty grown concepts are removed. Configured branches are never
merged or removed.

A dry run records the model's names in the store, so the real run that
follows names the same groups the same way without asking again.
Growth is idempotent: run again on a settled tree, it proposes nothing.
Grown concepts survive restarts and `reembed` (their definition is
recorded); a hard reset removes them with the tree.

```toml
[ltm.growth]
min_cluster = 4         # smallest group that becomes a concept
# cluster_distance = 1.25  # grouping cut (L2, centred unit vectors); default 1.25
split_at = 30           # a branch this full may get sub-branches
# merge_distance = 0.50  # grown concepts this close merge; default 0.50 for
#                        # text-embedding-004, else placement_max_distance × 0.45
auto = false            # also grow once at daemon start (needs a chat model)
```

`neurolithe eval-growth <set.json> [--cache <file>] [--chat <file>]
[--cutoff <d>] [--verbose]` holds each branch of a labelled set out in
turn and reports which groups growth would make and how many of the held-out
branch's documents they take. Without `--chat` it prints the grouping table
only (no model calls). On `eval/placement.json` with `text-embedding-004`
and Claude, growth recovered five of the ten held-out branches (money,
health, vehicles, admin, travel; 32 of their 85 documents) and proposed
nothing else.

## Search ranking

`query_memory` and `recall_ltm` each rank two lists: hits by meaning (vector
search) and hits by keyword (full-text search). They merge the lists by
reciprocal rank fusion: a hit scores Σ weight / (`rrf_k` + rank) over the
lists it appears in. Every key is optional:

```toml
[retrieval]
rrf_k = 5              # larger flattens the gap between top ranks (0–10000)
vector_weight = 1.0    # weight of the meaning list (>= 0)
keyword_weight = 1.05  # weight of the keyword list (>= 0; not both 0)
leg_k_factor = 4       # each list ranks leg_k_factor × k candidates (1–50)
fts_stopwords = true   # drop English stop-words from the keyword query
include_scores = false # add each direct hit's fused `score` to results
dialogue_k = 5         # original dialogue turns query_memory adds after the facts (0–50)
passage_chars = 600    # length of a document hit's matching passage (50–8000)
# max_distance = 1.0   # drop hits farther than this from the query (default: no cutoff)
graph_weight = 0.5     # weight of the graph list (>= 0; 0 = off)
graph_seed_hits = 0    # also follow the entities of this many top hits, at half weight (0–20)
category_weight = 1.0  # weight of the category list, for "what hobbies does Ana have?" questions (>= 0; 0 = off)
title_weight = 1.0     # weight of the title list: documents whose title carries the query's words (>= 0; 0 = off)
turn_cap = 1           # at most this many facts from one dialogue turn among the results (0 = no cap)
pool_factor = 3        # candidates read to apply turn_cap, as a multiple of k (1–10)
```

One dialogue turn often gives several facts that match a question alike
("Ana took the kids to the zoo", "the kids loved the penguins at the zoo").
Without a cap they can fill the top results while other turns a question
needs ("what has Ana done with her family?") sit just below the cut. With
`turn_cap = 1` (the default since 0.9) a recall reads `pool_factor × k`
ranked facts and takes the best one from each turn first; facts over the cap
fill only slots nothing else would, so a recall never returns fewer facts.
On the labelled set this put every evidence turn of 2–4 more of 53
questions in the top 10, at no cost to single-turn questions; set it to 0
for the 0.8 ranking. Facts stored without a source turn (`store_memory`,
documents) are never capped.

The title list (`title_weight`) holds the documents whose title carries the
query's words: in `recall_ltm` a document leaf's name, in `query_memory` the
first line of a document fact (its summary's heading). More of the query's
words rank higher, then the shorter title. A document that is *about*
"rental application" then outranks one that mentions it in passing. Words
are compared without case, stop-words or common endings ("Invoices" matches
"invoice"). Dialogue facts have no title, so conversation recall is
unchanged; set it to 0 for the 0.14 ranking.

The graph list holds facts linked to the people, places, organizations,
events, activities, topics, things and time periods the query names. Facts
link to shared entity nodes (one per name, after folding case, articles,
possessives, plurals and a few family words: "Ana's kids" = "ana's
children") and to the months of their resolved dates. A shared node counts
less the more facts link to it, so a speaker named in most facts adds
little. With `graph_weight` below the other weights, a fact found only
through the graph ranks below a fact either other list ranks first: one
wrong link can't put a fact on top. `query_memory`'s `graph` argument turns
the list off (or on) for one call.

The category list (since 0.13) is for questions that name a category: "What
hobbies does Ana have?", "Which places has the family visited?", "What
kinds of books does Theo read?". The facts that answer them name instances
("Ana took up pottery") and never the category word, and the question's
vector is mostly about the person it names, so all of that person's facts
rank alike. When a question starts `what|which [kind(s) of] <word>` followed
by a verb such as "has", "does" or "is" (or reads "what are Ana's
hobbies?"), and names a person, group or thing the graph knows, the list
holds the facts linked to what it names, and to the members of a group it
names ("Ana's family" → "Ana's kids"), ranked by closeness to the category
word alone. The word costs one embedding call the first time it is seen
(then it is kept in memory); no chat model is called. Other questions are
not touched. On the labelled set it found 1–4 more evidence turns in the
top 10 on three of four extracted stores (none fewer), and one or two
more in the top 30 on two; single-turn questions did not change. Search
time rose by about 1.5 ms per question on that set.

Only real things become entity nodes: a person, a group of people, a place,
an organization, an activity, a topic, a named event or outing, a title, a
pet or a specific owned or made thing (since 0.9 the extractor is asked to
list all of these a fact mentions, not only its people),
never a picture description or an abstract phrase ("family time"). A group
that belongs to someone links to its wider group ("Ana's younger kids" →
"Ana's kids" → "Ana's family"), and the graph list crosses those links, so a
question about Ana's family reaches facts about her kids; it does not cross
the link from "Ana's family" to "Ana", and two people's kids never share a
node. Relations are one of a fixed set (about, did, attended, visited, made,
owns, likes, dislikes, plans, located_in, member_of, works_at, with,
related_to; `during` for periods, `tagged` for document tags); the
extractor's own wording is kept as the edge's `label` and returned on
connections.

To measure a change on your own data, `neurolithe eval <set.json>` ingests a
labelled set of conversations (see `eval/retrieval.json`) into a temporary
store and reports how many of each question's evidence turns appear in the
top k for several search variants (turn cap and graph list on and off),
with "all evidence found" split into single-turn and multi-turn questions,
the average number of distinct turns and characters in the top k, and the
search time. `--extract` runs the chat model's extraction instead of the
set's own facts; `--hash-embeddings` runs offline; `--store <file>` keeps
the ingested store and, run again with the same file, searches it without
ingesting (no model calls), so variants can be compared on one extraction;
`--variants a,b` runs only the variants whose name contains one of them.

A weight of `0` switches that list off. The keyword weight is just above the
vector weight so that the two lists' first hits don't tie. To get 0.4.0's
ranking back, set `rrf_k = 60` and `keyword_weight = 1.0`.

Keyword search stems English words (Porter), so "painting" finds "painted".
For facts it reads only the fact text and its tags, not the JSON around them.

`dialogue_k` and `max_distance` are defaults; `query_memory` can override both
per call. `max_distance` is an L2 distance between embeddings: with unit-length
embeddings 0 means identical and about 1.4 means unrelated. It depends on the
embedding model, so calibrate it on your own data (call `query_memory` with a
`max_distance` and look at the `distance` each hit reports) before setting it
here. When it is set, every hit reports its `distance`.

## Hydration

The [`hydrate`](./mcp/hydrate.md) tool loads a long-term branch's documents
back into short-term memory. One optional key:

```toml
[hydration]
on_recall = false  # recall_ltm also loads the documents it returns into short-term memory
```

Without it, short-term memory only holds documents while they are new: a
document fact unused for a few weeks fades (`[decay]`) and `query_memory`
no longer finds it. With `on_recall` on, recalling a document brings it
back for the follow-up questions. Hydration never calls a model.

## Learning from dialogue

```toml
[stm]
extraction_context_turns = 4  # earlier turns of the session shown to the fact extractor (0–20)
merge_policy = "refine"       # or "replace"
fact_questions = false        # ask the extractor for the questions each fact answers
extraction_known_entities = 20  # entity names already stored shown to the extractor (0–100)
```

The fact extractor reads each new turn with the date it was said
(`push_dialogue`'s `timestamp`, else today) and the session's previous
`extraction_context_turns` turns, so it can resolve "she", "there" and "last
Saturday". Facts still come from the new turn only.

It is also shown up to `extraction_known_entities` entity names already in
the workspace (those the turn plausibly names, then the most connected) and
told to reuse a listed name when it means the same thing, so facts about
the same person, group or place land on one node. Each listed name costs a
few input tokens per call; 0 turns the list off.

`fact_questions` (default `false` since 0.9; `true` in 0.6–0.8) asks the
extractor for the questions each fact answers and embeds and indexes them
with the fact. On two benchmark conversations they made no measurable
difference to answers and cost about 13–15% of ingest time, so they are off
by default. Off: the extractor is not asked, a new fact alone is embedded,
its `questions` index column stays empty, and `neurolithe enrich` does
nothing.

Questions already stored (by 0.6–0.8, or with the setting on) are **kept
and still searched** whatever the setting: they are part of their fact's
stored vector and keyword index, and a fact that refines or reinforces one
keeps its questions. Turning the setting off changes only what new turns
store; nothing is re-embedded and no backfill is needed.

`merge_policy` decides what happens when a new fact is close enough to an
existing one to refine it (see `accommodation_threshold` below). With
`refine`, the new text replaces the old one only when it says everything the
old one did (all of the old fact's content words appear in it) or both come
from the same document; otherwise both are kept. `replace` always overwrites,
as releases before 0.5 did. Entity nodes (the people, places and things
facts are linked to) are never renamed and never merged with facts.

## Distance thresholds

Three vector-distance thresholds decide what NeuroLithe does with a new piece of
memory. Their right values depend on the embedding model, because every model
has its own distance scale:

| Key | Section | Decides |
|---|---|---|
| `placement_max_distance` | `[ltm]` | A document is filed under its nearest spine concept only within this distance; otherwise it goes to `inbox`. |
| `placement_min_margin` | `[ltm]` | A document is filed only if its nearest concept is at least this much closer than the second-nearest one; otherwise it goes to `inbox`. `0` (the default for every model) turns the rule off. |
| `assimilation_threshold` | `[stm]` | A new fact at or below this distance from an existing fact *is* that fact: the existing one is reinforced and keeps its text. |
| `accommodation_threshold` | `[stm]` | At or below this distance (but beyond assimilation), the new fact *refines* the existing one, which takes the new text (subject to `merge_policy`, above). Beyond it, a new fact is created. Must be larger than `assimilation_threshold`. |

The root of the tree is never a placement target: a document is filed under a
real branch or goes to `inbox`.

All of them are optional. For each one, NeuroLithe uses the first of:

1. the value in your config;
2. the embedding model's default from the table below;
3. the generic fallback (the `bge-small-en-v1.5` values). NeuroLithe then logs
   one warning at startup that suggests calibrating.

| Embedding model (canonical id) | placement | assimilation | accommodation |
|---|---|---|---|
| `local:bge-small-en-v1.5` (default), `local:bge-small-en-v1.5-q` | 0.96 | 0.40 | 0.58 |
| `text-embedding-004` (any provider, e.g. `vertex:`) | 1.10 | 0.15 | 0.35 |
| anything else | fallback: 0.96 | 0.40 | 0.58 |

The `bge-small-en-v1.5` values were calibrated with the real model on a small
English test set (accurate to about ±0.02). At these values, 70% of clear
documents are filed correctly, paraphrases merge, and distinct facts about the
same entity are not overwritten.

> **Placement needs a descriptive spine.** With the generic default spine
> (`notes`, `documents`), every document is about equally far from both
> concepts (≈ 0.96), so placement is essentially "everything goes to `inbox`",
> whatever the threshold. For filing to work, define your own
> [`[[ltm.spine]]`](#the-long-term-memory-spine) branches, each with a
> `description` that says what belongs there.

### Staying on the legacy 768-dim embedder

NeuroLithe ≤ 0.2 embedded with Google Vertex AI `text-embedding-004` (768-dim),
and its thresholds were measured for that model. To keep using it, for example
to open a pre-0.3 store without `neurolithe reembed`, configure it as the
embedder. The legacy thresholds are then applied automatically:

```toml
[llm]
embedding_provider = "vertex"          # service-account key at GOOGLE_APPLICATION_CREDENTIALS
embedding_model = "text-embedding-004"
embedding_project = "your-gcp-project-id"
embedding_location = "us-central1"

# Optional: pin the legacy calibration explicitly (these are already the
# defaults for text-embedding-004).
[ltm]
placement_max_distance = 1.10
[stm]
assimilation_threshold = 0.15
accommodation_threshold = 0.35
```

`inspect` with `view: "placement"` shows `source: model_default` (or `config` if pinned) with
these values, which confirms that the legacy calibration is in effect.

Distances are sqlite-vec L2 distances (for unit-length embeddings,
L2 = √(2 − 2·cosine)). All values must be finite and greater than 0, except
`placement_min_margin`, which may be 0. A key in the wrong section is rejected,
so it can't be silently ignored.

```toml
[ltm]
placement_max_distance = 0.9

[stm]
assimilation_threshold = 0.25
accommodation_threshold = 0.40
```

### Calibrating with `inspect` (`view: "placement"`)

The `inspect` MCP tool with `view: "placement"` reports the effective `thresholds`, each with its
`source` (`config`, `model_default` or `fallback`). It also reports `probes`.
For each of a sample of stored documents, a probe gives:

- `nearest_concept` and `distance`;
- `runner_up_concept` and `runner_up_distance`, the second-nearest concept;
- `margin`, the difference between the two distances;
- `decision`, what placement would do with the current values: `file`,
  `inbox_too_far` or `inbox_ambiguous`.

The root is never a candidate. To tune placement:

1. Store a representative set of documents (for example with
   `remember_document`).
2. Call `inspect` with `view: "placement"` and `sample` 100–500 and look at the `distance`
   values.
3. Set `placement_max_distance` just above the distances of documents that
   clearly belong to their concept. Documents with larger distances go to
   `inbox`. A value below almost all probes files everything into `inbox`.
4. Optionally set `placement_min_margin`. Documents that belong to no single
   branch tend to have a small `margin`, so a margin a little above theirs
   sends them to `inbox` instead of a wrong branch.
5. Restart. The resolved values are also logged at startup.

The STM thresholds are tuned the same way, on the distance between facts you
would or wouldn't want merged. Keep `assimilation_threshold` small (near
duplicates only), because merged facts lose their separate wording.

## Kafka mode

`[kafka]`, `[kafka.topics]` and `[kafka.client]` configure the optional daemon.
See [Kafka Mode](./kafka.md).
