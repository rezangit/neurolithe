//! Retrieval evaluation (`neurolithe eval`): how many of the labelled
//! evidence turns a recall returns in its top k.
//!
//! A set (see `eval/retrieval.json`) holds short conversations, each turn
//! with the facts a good extractor would take from it, and questions labelled
//! with the turns whose facts answer them. A run ingests every conversation
//! into one fresh in-memory store through the real Sleep pipeline (extraction,
//! merging, graph links), then asks each question and maps every recalled
//! fact back to the turn it was taken from. A labelled turn is *covered* at k
//! when a fact from it is among the first k hits.
//!
//! Extraction is either the set's own facts (deterministic: measures search
//! and storage) or the configured chat model (`--extract`: measures the
//! extraction prompt too). Embeddings are the configured embedder or, for
//! tests and offline runs, [`HashEmbedder`].

use crate::domain::category::category_word;
use crate::domain::cognition::conflict_resolver::ConflictResolver;
use crate::domain::extraction::MESSAGE_HEADING;
use crate::domain::models::{
    CategoryProbe, CclDefinition, Episode, REALITY_CCL, RecallOptions, SessionId, TenantId,
    TimeFilter,
};
use crate::domain::ports::{
    ChatModel, Embedder, ExtractedFact, ExtractedRelationship, MemoryRepository,
};
use crate::domain::thresholds::Thresholds;
use crate::domain::tuning::{Learning, Ranking};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A labelled retrieval set.
#[derive(Debug, Deserialize)]
pub struct EvalSet {
    pub conversations: Vec<Conversation>,
}

#[derive(Debug, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub turns: Vec<Turn>,
    #[serde(default)]
    pub questions: Vec<Question>,
}

/// One message: `"Name: text"`, said on `date` (`YYYY-MM-DD`).
#[derive(Debug, Deserialize)]
pub struct Turn {
    pub id: String,
    pub date: String,
    pub text: String,
    /// What a good extractor takes from the turn (fixture mode).
    #[serde(default)]
    pub facts: Vec<FixtureFact>,
}

/// A fact in the set's compact form.
#[derive(Debug, Clone, Deserialize)]
pub struct FixtureFact {
    pub fact: String,
    /// The questions it answers.
    #[serde(default)]
    pub q: Vec<String>,
    /// The time expression as said.
    #[serde(default)]
    pub when: Option<String>,
    /// What it mentions: `[name, type]` or `[name, type, relation]`.
    #[serde(default)]
    pub ents: Vec<Vec<String>>,
}

impl FixtureFact {
    fn extracted(&self) -> ExtractedFact {
        ExtractedFact {
            fact: self.fact.clone(),
            ccl: REALITY_CCL.into(),
            tags: Vec::new(),
            questions: self.q.clone(),
            when: self.when.clone(),
            relationships: self
                .ents
                .iter()
                .filter_map(|e| {
                    let name = e.first()?.clone();
                    Some(ExtractedRelationship {
                        label: None,
                        target_entity: name,
                        relation: e.get(2).cloned().unwrap_or_else(|| "mentions".into()),
                        ccl: REALITY_CCL.into(),
                        valid_from: None,
                        valid_until: None,
                        entity_type: e.get(1).cloned(),
                    })
                })
                .collect(),
        }
    }
}

/// A question and the turns (ids within its conversation) that answer it.
#[derive(Debug, Deserialize)]
pub struct Question {
    pub q: String,
    pub evidence: Vec<String>,
    /// A label for reporting this question's kind on its own as well as in
    /// the totals ("group-list", "past-date"…).
    #[serde(default)]
    pub group: Option<String>,
}

impl EvalSet {
    pub fn from_json(text: &str) -> Result<Self> {
        let set: EvalSet = serde_json::from_str(text).context("reading the evaluation set")?;
        for c in &set.conversations {
            let ids: BTreeSet<&str> = c.turns.iter().map(|t| t.id.as_str()).collect();
            for q in &c.questions {
                for e in &q.evidence {
                    anyhow::ensure!(
                        ids.contains(e.as_str()),
                        "conversation {}: question {:?} names unknown turn {e}",
                        c.id,
                        q.q
                    );
                }
            }
        }
        Ok(set)
    }

    pub fn question_count(&self) -> usize {
        self.conversations.iter().map(|c| c.questions.len()).sum()
    }
}

/// Returns each turn's fixture facts: the extractor of fixture mode.
struct FixtureExtractor {
    by_text: HashMap<String, Vec<FixtureFact>>,
}

impl FixtureExtractor {
    fn new(set: &EvalSet) -> Self {
        let mut by_text = HashMap::new();
        for c in &set.conversations {
            for t in &c.turns {
                by_text.insert(t.text.trim().to_string(), t.facts.clone());
            }
        }
        Self { by_text }
    }
}

#[async_trait::async_trait]
impl ChatModel for FixtureExtractor {
    async fn extract_facts(&self, input: &str, _: &[CclDefinition]) -> Result<Vec<ExtractedFact>> {
        let message = input
            .split_once(MESSAGE_HEADING)
            .map(|(_, m)| m.trim())
            .unwrap_or(input.trim());
        Ok(self
            .by_text
            .get(message)
            .map(|facts| facts.iter().map(FixtureFact::extracted).collect())
            .unwrap_or_default())
    }
    async fn generate_ccl_description(&self, _: &str, _: &str) -> Result<String> {
        Ok("evaluation layer".into())
    }
    async fn compress_context(&self, _: &str) -> Result<String> {
        Ok(String::new())
    }
}

/// A deterministic offline embedder: hashed bag of stemmed content words
/// (and their pairs), L2-normalised. Similar wording gives near vectors;
/// it knows no synonyms. For tests and runs without an embedding model.
pub struct HashEmbedder {
    pub dim: usize,
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[async_trait::async_trait]
impl Embedder for HashEmbedder {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.dim];
        let terms = crate::domain::ranking::content_terms(text);
        for t in &terms {
            v[(fnv1a(t) % self.dim as u64) as usize] += 1.0;
        }
        for pair in terms.windows(2) {
            v[(fnv1a(&format!("{} {}", pair[0], pair[1])) % self.dim as u64) as usize] += 0.5;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
        } else {
            v[0] = 1.0;
        }
        Ok(v)
    }
    async fn embedding_dim(&self) -> Result<usize> {
        Ok(self.dim)
    }
    fn embedding_model_id(&self) -> String {
        "hash:bag-of-words".into()
    }
}

/// Counts embedding calls (ingest cost).
struct Counting {
    inner: Arc<dyn Embedder>,
    calls: AtomicUsize,
}

#[async_trait::async_trait]
impl Embedder for Counting {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.embed_text(text).await
    }
}

/// Counts extraction calls (ingest cost).
struct CountingChat {
    inner: Arc<dyn ChatModel>,
    calls: AtomicUsize,
    /// Characters of extractor input (the user message; the system prompt
    /// is constant and reported apart).
    input_chars: AtomicUsize,
    extractions: AtomicUsize,
}

#[async_trait::async_trait]
impl ChatModel for CountingChat {
    async fn extract_facts(&self, d: &str, c: &[CclDefinition]) -> Result<Vec<ExtractedFact>> {
        self.extract_facts_with(d, c, &Default::default()).await
    }
    async fn extract_facts_with(
        &self,
        d: &str,
        c: &[CclDefinition],
        o: &crate::domain::ports::ExtractionOptions,
    ) -> Result<Vec<ExtractedFact>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.extractions.fetch_add(1, Ordering::Relaxed);
        self.input_chars.fetch_add(d.len(), Ordering::Relaxed);
        self.inner.extract_facts_with(d, c, o).await
    }
    async fn generate_ccl_description(&self, n: &str, c: &str) -> Result<String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.generate_ccl_description(n, c).await
    }
    async fn compress_context(&self, m: &str) -> Result<String> {
        self.inner.compress_context(m).await
    }
}

/// How a run stores and searches.
#[derive(Debug, Clone)]
pub struct EvalConfig {
    /// The cut-offs reported.
    pub ks: Vec<usize>,
    pub ranking: Ranking,
    pub thresholds: Thresholds,
    pub learning: Learning,
    /// The search variants compared: (name, options).
    pub modes: Vec<(String, RecallOptions)>,
    /// Keep the ingested store in this file; when it already holds this
    /// set's turns, search it without ingesting again (no model calls), so
    /// variants can be compared on one extraction.
    pub store: Option<std::path::PathBuf>,
}

/// Coverage of one search variant at one k.
#[derive(Debug, Clone, PartialEq)]
pub struct Coverage {
    pub k: usize,
    /// Labelled evidence turns represented in the top k.
    pub evidence_found: usize,
    pub evidence_total: usize,
    /// Questions with every evidence turn represented.
    pub complete: usize,
    pub questions: usize,
    /// The same, for questions with two or more evidence turns.
    pub multi_complete: usize,
    pub multi_questions: usize,
    /// The same, for questions with one evidence turn.
    pub single_complete: usize,
    pub single_questions: usize,
    /// Distinct source turns among the top k, summed over questions.
    pub distinct_turns: usize,
    /// Characters of fact text in the top k, summed over questions (the
    /// context a caller would read).
    pub context_chars: usize,
}

impl Coverage {
    pub fn evidence_rate(&self) -> f64 {
        self.evidence_found as f64 / self.evidence_total.max(1) as f64
    }
    /// Average distinct source turns in the top k.
    pub fn avg_distinct_turns(&self) -> f64 {
        self.distinct_turns as f64 / self.questions.max(1) as f64
    }
    /// Average characters of fact text in the top k.
    pub fn avg_context_chars(&self) -> f64 {
        self.context_chars as f64 / self.questions.max(1) as f64
    }
}

/// One search variant's result.
#[derive(Debug, Clone)]
pub struct ModeResult {
    pub name: String,
    /// Coverage at each k.
    pub coverage: Vec<Coverage>,
    /// What it missed at the largest k.
    pub misses: Misses,
    /// Average wall time of one search at the largest k, in milliseconds
    /// (the variant as a whole; per-group rows repeat it).
    pub ms_per_query: f64,
}

/// What one variant missed at the largest k: (question, missing turn ids).
pub type Misses = Vec<(String, Vec<String>)>;

/// The result of a run.
#[derive(Debug, Clone)]
pub struct EvalReport {
    pub turns: usize,
    pub facts: usize,
    /// Turns no stored fact was taken from.
    pub turns_without_facts: usize,
    /// Each turn (`conversation/turn`) with the facts stored from it, in
    /// ingest order; a turn with none has an empty list.
    pub facts_by_turn: Vec<(String, Vec<String>)>,
    pub extraction_calls: usize,
    pub embedding_calls: usize,
    pub entities: usize,
    pub edges: usize,
    /// The fact graph's shape after ingest.
    pub shape: crate::domain::ports::GraphShape,
    /// The speakers' names (before the colon of each turn), lowercase: a
    /// fact linked only to its speaker is linked to nothing specific.
    pub speakers: BTreeSet<String>,
    /// Average characters of extractor input (user message) per call.
    pub input_chars_per_extraction: f64,
    /// Average questions per fact.
    pub questions_per_fact: f64,
    /// Distinct questions written for three or more facts (too generic).
    pub shared_questions: usize,
    /// Per variant (and per variant and question group).
    pub modes: Vec<ModeResult>,
}

const TENANT: &str = "eval";

/// One question's run.
struct QuestionResult {
    group: Option<String>,
    question: String,
    /// Its labelled turns.
    wanted: Vec<String>,
    /// Each hit's source turn (if known) and fact length, best first.
    hits: Vec<(Option<String>, usize)>,
}

/// Coverage at each of `ks` over `results` (group, question, wanted turns,
/// hit turns best first), and what was missed at `k_max`.
fn score<'a>(
    ks: &[usize],
    k_max: usize,
    results: impl Iterator<Item = &'a QuestionResult>,
) -> (Vec<Coverage>, Misses) {
    let mut cov: Vec<Coverage> = ks
        .iter()
        .map(|&k| Coverage {
            k,
            evidence_found: 0,
            evidence_total: 0,
            complete: 0,
            questions: 0,
            multi_complete: 0,
            multi_questions: 0,
            single_complete: 0,
            single_questions: 0,
            distinct_turns: 0,
            context_chars: 0,
        })
        .collect();
    let mut misses = Vec::new();
    for r in results {
        let wanted = &r.wanted;
        for cv in cov.iter_mut() {
            let top: BTreeSet<&String> = r
                .hits
                .iter()
                .take(cv.k)
                .filter_map(|h| h.0.as_ref())
                .collect();
            cv.distinct_turns += top.len();
            cv.context_chars += r.hits.iter().take(cv.k).map(|h| h.1).sum::<usize>();
            let found = wanted.iter().filter(|w| top.contains(w)).count();
            cv.evidence_found += found;
            cv.evidence_total += wanted.len();
            cv.questions += 1;
            let complete = found == wanted.len();
            cv.complete += usize::from(complete);
            if wanted.len() > 1 {
                cv.multi_questions += 1;
                cv.multi_complete += usize::from(complete);
            } else {
                cv.single_questions += 1;
                cv.single_complete += usize::from(complete);
            }
            if cv.k == k_max && !complete {
                misses.push((
                    r.question.clone(),
                    wanted
                        .iter()
                        .filter(|w| !top.contains(w))
                        .cloned()
                        .collect(),
                ));
            }
        }
    }
    (cov, misses)
}

/// Ingest `set` into a fresh in-memory store and score each variant.
/// `chat = None` uses the set's own facts.
pub async fn run_eval(
    set: &EvalSet,
    embedder: Arc<dyn Embedder>,
    dim: usize,
    chat: Option<Arc<dyn ChatModel>>,
    cfg: &EvalConfig,
) -> Result<EvalReport> {
    let conn = crate::infrastructure::database::init_db(cfg.store.as_ref())?;
    crate::infrastructure::schema::init_schema(&conn, dim)?;
    // Episode ids already stored (a kept store), in ingest order.
    let stored_episodes: Vec<i64> = {
        let mut stmt = conn.prepare("SELECT id FROM episodes WHERE tenant_id = ?1 ORDER BY id")?;
        stmt.query_map([TENANT], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    let set_turns: usize = set.conversations.iter().map(|c| c.turns.len()).sum();
    anyhow::ensure!(
        stored_episodes.is_empty() || stored_episodes.len() == set_turns,
        "the kept store holds {} turns, the set {set_turns}: use a new store file",
        stored_episodes.len()
    );
    let reuse = !stored_episodes.is_empty();
    let repo: Arc<dyn MemoryRepository> = Arc::new(
        crate::infrastructure::repository::SqliteMemoryRepository::new(conn)
            .with_ranking(cfg.ranking.clone()),
    );
    let embedder = Arc::new(Counting {
        inner: embedder,
        calls: AtomicUsize::new(0),
    });
    let chat = Arc::new(CountingChat {
        inner: chat.unwrap_or_else(|| Arc::new(FixtureExtractor::new(set))),
        calls: AtomicUsize::new(0),
        input_chars: AtomicUsize::new(0),
        extractions: AtomicUsize::new(0),
    });
    let mut worker = crate::application::sleep::SleepWorker::new(
        repo.clone(),
        embedder.clone(),
        Some(chat.clone()),
        7.0,
        1.0,
        ConflictResolver::from_thresholds(&cfg.thresholds),
    );
    worker.set_learning(cfg.learning);
    let tenant = TenantId(TENANT.into());

    // Ingest, remembering which turn each episode is.
    let mut turn_of: HashMap<i64, String> = HashMap::new();
    let mut turn_order: Vec<String> = Vec::new();
    let mut turns = 0;
    let mut reused = stored_episodes.into_iter();
    for c in &set.conversations {
        let session = SessionId(c.id.clone());
        for t in &c.turns {
            if reuse {
                let id = reused.next().expect("counted above");
                turn_of.insert(id, format!("{}/{}", c.id, t.id));
                turn_order.push(format!("{}/{}", c.id, t.id));
                turns += 1;
                continue;
            }
            let mut ep = Episode {
                id: None,
                tenant_id: tenant.clone(),
                session_id: session.clone(),
                raw_dialogue: t.text.clone(),
                ccl: REALITY_CCL.into(),
                created_at: None,
                occurred_at: Some(t.date.clone()),
            };
            let id = repo.store_episode(&ep)?;
            ep.id = Some(id);
            let context =
                repo.recent_episodes(&tenant, &session, id, cfg.learning.context_turns)?;
            worker
                .process_episode_with_context(&ep, &context)
                .await
                .with_context(|| format!("ingesting turn {}/{}", c.id, t.id))?;
            turn_of.insert(id, format!("{}/{}", c.id, t.id));
            turn_order.push(format!("{}/{}", c.id, t.id));
            turns += 1;
        }
    }
    let extraction_calls = chat.calls.load(Ordering::Relaxed);
    let embedding_calls = embedder.calls.load(Ordering::Relaxed);

    let sources = repo.fact_sources(&tenant)?;
    let mut fact_turn: HashMap<String, String> = HashMap::new();
    let mut turns_with_facts = BTreeSet::new();
    for (fact, ep) in &sources {
        if let Some(turn) = ep.and_then(|e| turn_of.get(&e)) {
            fact_turn
                .entry(fact.clone())
                .or_insert_with(|| turn.clone());
            turns_with_facts.insert(turn.clone());
        }
    }
    let facts_by_turn = turn_order
        .iter()
        .map(|t| {
            let facts = sources
                .iter()
                .filter(|(_, ep)| ep.and_then(|e| turn_of.get(&e)) == Some(t))
                .map(|(f, _)| f.clone())
                .collect();
            (t.clone(), facts)
        })
        .collect();
    let stats = repo.graph_stats(&tenant)?;
    let shape = repo.graph_shape(&tenant)?;
    let input_chars_per_extraction = chat.input_chars.load(Ordering::Relaxed) as f64
        / chat.extractions.load(Ordering::Relaxed).max(1) as f64;
    let (questions_per_fact, shared_questions) = question_stats(&repo.export_tenant(&tenant)?);

    let k_max = cfg.ks.iter().copied().max().unwrap_or(10);
    let mut modes = Vec::new();
    // Question embeddings, once (not part of a variant's search time).
    let mut question_embeddings = HashMap::new();
    // And each question's category word, as a search would see it.
    let mut categories: HashMap<String, Option<CategoryProbe>> = HashMap::new();
    let mut word_embeddings: HashMap<String, Vec<f32>> = HashMap::new();
    for c in &set.conversations {
        for q in &c.questions {
            if !question_embeddings.contains_key(&q.q) {
                question_embeddings.insert(q.q.clone(), embedder.inner.embed_text(&q.q).await?);
            }
            if !categories.contains_key(&q.q) {
                let probe = match category_word(&q.q) {
                    Some(word) => {
                        if !word_embeddings.contains_key(&word) {
                            let e = embedder.inner.embed_text(&word).await?;
                            word_embeddings.insert(word.clone(), e);
                        }
                        Some(CategoryProbe {
                            embedding: word_embeddings[&word].clone(),
                            word,
                        })
                    }
                    None => None,
                };
                categories.insert(q.q.clone(), probe);
            }
        }
    }
    for (name, opts) in &cfg.modes {
        // Each question's labelled turns and the turns of its hits.
        let mut results: Vec<QuestionResult> = Vec::new();
        let mut searched = std::time::Duration::ZERO;
        for c in &set.conversations {
            for q in &c.questions {
                let emb = &question_embeddings[&q.q];
                let opts = &RecallOptions {
                    category: categories[&q.q].clone(),
                    ..opts.clone()
                };
                let started = std::time::Instant::now();
                let hits = repo.query_facts(
                    &q.q,
                    emb,
                    &tenant,
                    &TimeFilter::default(),
                    &[REALITY_CCL.to_string()],
                    k_max,
                    opts,
                )?;
                searched += started.elapsed();
                let hits = hits
                    .iter()
                    .map(|h| (fact_turn.get(&h.fact).cloned(), h.fact.chars().count()))
                    .collect();
                let wanted = q.evidence.iter().map(|e| format!("{}/{e}", c.id)).collect();
                results.push(QuestionResult {
                    group: q.group.clone(),
                    question: q.q.clone(),
                    wanted,
                    hits,
                });
            }
        }
        let ms_per_query = searched.as_secs_f64() * 1000.0 / results.len().max(1) as f64;
        let (coverage, misses) = score(&cfg.ks, k_max, results.iter());
        modes.push(ModeResult {
            name: name.clone(),
            coverage,
            misses,
            ms_per_query,
        });
        let groups: BTreeSet<&String> = results.iter().filter_map(|r| r.group.as_ref()).collect();
        for g in groups {
            let (coverage, misses) = score(
                &cfg.ks,
                k_max,
                results.iter().filter(|r| r.group.as_ref() == Some(g)),
            );
            modes.push(ModeResult {
                name: format!("{name} — {g} only"),
                coverage,
                misses,
                ms_per_query,
            });
        }
    }

    let speakers = set
        .conversations
        .iter()
        .flat_map(|c| &c.turns)
        .filter_map(|t| t.text.split_once(':').map(|(s, _)| s.trim().to_lowercase()))
        .collect();
    Ok(EvalReport {
        speakers,
        turns,
        facts: sources.len(),
        turns_without_facts: turns - turns_with_facts.len(),
        facts_by_turn,
        extraction_calls,
        embedding_calls,
        entities: stats.0,
        edges: stats.1,
        shape,
        input_chars_per_extraction,
        questions_per_fact,
        shared_questions,
        modes,
    })
}

/// (average questions per fact, distinct questions on three or more facts)
/// from a tenant export.
fn question_stats(export: &str) -> (f64, usize) {
    let v: serde_json::Value = serde_json::from_str(export).unwrap_or_default();
    let facts = v["extracted_facts"].as_array().cloned().unwrap_or_default();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total = 0;
    let mut n = 0;
    for f in &facts {
        if f.get("kind").is_some() || f.get("fact").is_none() {
            continue;
        }
        n += 1;
        for q in f["questions"].as_array().into_iter().flatten() {
            if let Some(q) = q.as_str() {
                total += 1;
                *counts.entry(q.to_lowercase()).or_default() += 1;
            }
        }
    }
    (
        total as f64 / n.max(1) as f64,
        counts.values().filter(|c| **c >= 3).count(),
    )
}

impl EvalReport {
    /// The report as plain text.
    /// Every turn and the facts stored from it, one block per turn.
    pub fn render_facts(&self) -> String {
        let mut out = String::new();
        for (turn, facts) in &self.facts_by_turn {
            out.push_str(&format!("{turn}: {} fact(s)\n", facts.len()));
            for f in facts {
                out.push_str(&format!("    {f}\n"));
            }
        }
        out
    }

    pub fn render(&self, verbose: bool) -> String {
        let mut out = format!(
            "Ingest: {} turns, {} facts, {} turns without a fact, {} entity/period nodes, {} \
             edges; {} extraction call(s), {} embedding call(s) ({:.2} per turn); {:.2} \
             questions per fact, {} question(s) shared by 3+ facts\n",
            self.turns,
            self.facts,
            self.turns_without_facts,
            self.entities,
            self.edges,
            self.extraction_calls,
            self.embedding_calls,
            self.embedding_calls as f64 / self.turns.max(1) as f64,
            self.questions_per_fact,
            self.shared_questions
        );
        out.push_str(&format!(
            "Graph: {} entity node(s) ({} with one edge), {} period node(s), {} edge(s), {} \
             relation name(s), {} group link(s); extractor input {:.0} chars (~{:.0} tokens) per \
             call\n",
            self.shape.entity_nodes,
            self.shape.single_edge_entities,
            self.shape.period_nodes,
            self.shape.edges,
            self.shape.relation_names,
            self.shape.group_edges,
            self.input_chars_per_extraction,
            self.input_chars_per_extraction / 4.0
        ));
        let per = &self.shape.facts_per_entity;
        let bucket = |lo: usize, hi: usize| per.iter().filter(|c| (lo..=hi).contains(*c)).count();
        let only_speaker = self
            .shape
            .fact_entities
            .iter()
            .filter(|names| {
                !names.is_empty()
                    && names
                        .iter()
                        .all(|n| self.speakers.contains(&n.to_lowercase()))
            })
            .count();
        let unlinked = self
            .shape
            .fact_entities
            .iter()
            .filter(|n| n.is_empty())
            .count();
        out.push_str(&format!(
            "Facts per entity node: {} with 1, {} with 2-20, {} with 21-59, {} with 60+ (largest \
             {}); facts linked to no entity (a period at most) {}, only to speakers {} (of {})\n",
            bucket(1, 1),
            bucket(2, 20),
            bucket(21, 59),
            bucket(60, usize::MAX),
            per.first().copied().unwrap_or(0),
            unlinked,
            only_speaker,
            self.shape.fact_entities.len()
        ));
        for m in &self.modes {
            out.push_str(&format!("\n{} ({:.2} ms/search)\n", m.name, m.ms_per_query));
            out.push_str(
                "   k  evidence turns      all evidence  single-turn all  multi-turn all  \
                 distinct turns  context chars\n",
            );
            for c in &m.coverage {
                out.push_str(&format!(
                    "{:>4}  {:>3}/{:<3} {:>5.1}%   {:>3}/{:<3}       {:>3}/{:<3}         \
                     {:>3}/{:<3}         {:>6.1}       {:>7.0}\n",
                    c.k,
                    c.evidence_found,
                    c.evidence_total,
                    100.0 * c.evidence_rate(),
                    c.complete,
                    c.questions,
                    c.single_complete,
                    c.single_questions,
                    c.multi_complete,
                    c.multi_questions,
                    c.avg_distinct_turns(),
                    c.avg_context_chars()
                ));
            }
            if verbose {
                for (q, missing) in &m.misses {
                    out.push_str(&format!("  missed {missing:?}: {q}\n"));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The repository's own labelled set, fixture extraction, hashed
    /// embeddings: a fast regression check that runs with `cargo test`.
    pub(crate) async fn run_set(modes: Vec<(String, RecallOptions)>) -> EvalReport {
        let set = EvalSet::from_json(include_str!("../../eval/retrieval.json")).unwrap();
        let (thresholds, _) = Thresholds::resolve("hash:bag-of-words", Default::default()).unwrap();
        let cfg = EvalConfig {
            ks: vec![3, 5, 10],
            ranking: Ranking::default(),
            thresholds,
            learning: Learning::default(),
            modes,
            store: None,
        };
        run_eval(&set, Arc::new(HashEmbedder { dim: 256 }), 256, None, &cfg)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn the_labelled_set_runs_and_scores() {
        let report = run_set(vec![("default".into(), RecallOptions::default())]).await;
        assert!(report.facts > 50, "{}", report.render(true));
        // One extraction per turn, plus the one description of a new layer.
        assert!(report.extraction_calls <= report.turns + 1);
        let at10 = report.modes[0].coverage.iter().find(|c| c.k == 10).unwrap();
        assert!(at10.evidence_total > 40);
        // A floor, not a target: a change that loses retrieval fails here.
        assert!(at10.evidence_rate() > 0.6, "{}", report.render(true));
    }

    /// The default cap of one fact per turn (0.9) spreads the top 10 over
    /// more turns and loses no evidence there, on the labelled set.
    #[tokio::test]
    async fn the_turn_cap_spreads_results_over_turns() {
        use crate::domain::selection::Selection;
        let report = run_set(vec![
            (
                "off".into(),
                RecallOptions {
                    selection: Some(Selection::off()),
                    ..Default::default()
                },
            ),
            ("default".into(), RecallOptions::default()),
        ])
        .await;
        let at10 = |name: &str| {
            report
                .modes
                .iter()
                .find(|m| m.name == name)
                .unwrap()
                .coverage
                .iter()
                .find(|c| c.k == 10)
                .unwrap()
                .clone()
        };
        let (off, on) = (at10("off"), at10("default"));
        assert!(on.complete >= off.complete, "{}", report.render(true));
        assert!(on.evidence_found >= off.evidence_found);
        assert!(on.avg_distinct_turns() > off.avg_distinct_turns());
        assert!(on.single_complete >= off.single_complete);
    }

    #[test]
    fn hash_embedder_is_deterministic_and_normalised() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let e = HashEmbedder { dim: 64 };
        let a = rt.block_on(e.embed_text("Ana paints landscapes")).unwrap();
        let b = rt.block_on(e.embed_text("Ana paints landscapes")).unwrap();
        assert_eq!(a, b);
        let n: f32 = a.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-5);
    }
}
