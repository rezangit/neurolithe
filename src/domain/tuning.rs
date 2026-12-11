//! Tuning knobs of the memory engine, in one place.
//!
//! The constants shape behaviour (how fast notes fade out of recall, how much
//! session history stays raw, how many hits a recall returns) but are not
//! exposed in the config file. [`Ranking`] is the STM search fusion, set from
//! the config file's `[retrieval]` section. Other configurable values
//! (half-lives, distance thresholds, intervals) live in `AppConfig`. Storage
//! mechanics, such as KNN over-fetch, stay next to the SQL that needs them.

/// STM relevance below which a decayed node is archived: it leaves recall and
/// the vector index. Nodes start at 1.0, so an untouched node is archived after
/// ~3.3 half-lives.
pub const ARCHIVE_THRESHOLD: f64 = 0.1;

/// Number of hits an STM recall returns when the caller names no breadth.
pub const STM_RECALL_K: usize = 10;

/// Number of related facts a session pulls from STM as context for a
/// dialogue turn.
pub const SESSION_CONTEXT_K: usize = 5;

/// Estimated session size (tokens) at which older messages are compressed
/// into the running summary.
pub const SESSION_TOKEN_THRESHOLD: usize = 4000;

/// Newest messages a session keeps verbatim when it compresses or trims.
pub const SESSION_KEEP_RECENT: usize = 10;

/// Rough characters per token for session size estimates (GPT tokenizer
/// heuristic).
pub const CHARS_PER_TOKEN: usize = 4;

/// How STM search fuses its two ranked legs, the vector (semantic) leg and
/// the FTS5 keyword leg, by reciprocal rank fusion: each leg ranks its own
/// top `leg_k_factor × k` candidates, and a node's score is
/// `Σ weight / (rrf_k + rank)` over the legs it appears in. A rank, unlike a
/// raw vector distance or BM25 value, means the same in both legs.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranking {
    /// RRF damping constant: larger flattens the gap between top ranks.
    pub rrf_k: f64,
    /// Weight of the vector leg.
    pub vector_weight: f64,
    /// Weight of the keyword leg.
    pub keyword_weight: f64,
    /// Each leg's candidate list is `leg_k_factor × k` long.
    pub leg_k_factor: usize,
    /// Drop English stop-words from the keyword query (a query made only of
    /// stop-words keeps them, so it still searches).
    pub fts_stopwords: bool,
    /// Return each direct hit's fused score with the results.
    pub include_scores: bool,
    /// Original dialogue turns an STM recall adds after its facts (their own
    /// slots: they never displace a fact). 0 = off.
    pub dialogue_k: usize,
    /// Length (characters) of the matching passage an LTM document hit
    /// carries. 0 = no passages.
    pub passage_chars: usize,
    /// Drop hits whose vector distance from the query is above this, so a
    /// query about something never said can come back empty. `None` = off
    /// (the nearest hits are always returned).
    pub max_distance: Option<f64>,
    /// Weight of the graph leg (see `domain::graph`): facts linked to the
    /// entities and periods the query mentions, ranked by how specific the
    /// shared nodes are. A graph-only hit at rank 1 scores at most
    /// `graph_weight / (rrf_k + 1)`, below a hit both other legs rank first,
    /// so one wrong link can't put a fact on top. 0 = off.
    pub graph_weight: f64,
    /// Also follow the entities of this many top direct hits, at half weight.
    pub graph_seed_hits: usize,
    /// Weight of the category leg (see `domain::category`): for a question
    /// that names a category ("what hobbies does Ana have?"), the facts
    /// linked to the people and groups it names, ranked by closeness to the
    /// category word. 0 = off.
    pub category_weight: f64,
    /// Weight of the title leg (see `domain::title`): documents whose title
    /// carries the query's words, more of them first. Dialogue facts have no
    /// title, so it only moves documents. 0 = off.
    pub title_weight: f64,
    /// How a recall picks its k facts from the ranked candidates (see
    /// `domain::selection`).
    pub selection: crate::domain::selection::Selection,
}

/// Default graph-leg weight.
pub const DEFAULT_GRAPH_WEIGHT: f64 = 0.5;
/// Default category-leg weight.
pub const DEFAULT_CATEGORY_WEIGHT: f64 = 1.0;
/// Default title-leg weight.
pub const DEFAULT_TITLE_WEIGHT: f64 = 1.0;
/// Largest accepted `graph_seed_hits`.
pub const MAX_GRAPH_SEED_HITS: usize = 20;

/// Default RRF damping constant. The RRF paper's 60 barely separates rank 1
/// from rank 40 at our leg depths; a small constant ranked better on every
/// search path in our retrieval evaluation.
pub const DEFAULT_RRF_K: f64 = 5.0;
/// Default keyword-leg weight. Slightly above the vector leg's 1.0 so that
/// the two legs' top hits don't tie exactly, which otherwise always favoured
/// the vector hit and cost rank-1 precision.
pub const DEFAULT_KEYWORD_WEIGHT: f64 = 1.05;
/// Default per-leg candidate list length, as a multiple of `k`.
pub const DEFAULT_LEG_K_FACTOR: usize = 4;
/// Largest accepted `leg_k_factor` (it multiplies the KNN breadth).
pub const MAX_LEG_K_FACTOR: usize = 50;
/// Largest accepted `rrf_k`.
pub const MAX_RRF_K: f64 = 10_000.0;
/// Default number of dialogue turns a recall adds after its facts.
pub const DEFAULT_DIALOGUE_K: usize = 5;
/// Largest accepted `dialogue_k`.
pub const MAX_DIALOGUE_K: usize = 50;
/// Default passage length for LTM document hits, in characters.
pub const DEFAULT_PASSAGE_CHARS: usize = 600;
/// Largest accepted `passage_chars`.
pub const MAX_PASSAGE_CHARS: usize = 8_000;

impl Default for Ranking {
    fn default() -> Self {
        Self {
            rrf_k: DEFAULT_RRF_K,
            vector_weight: 1.0,
            keyword_weight: DEFAULT_KEYWORD_WEIGHT,
            leg_k_factor: DEFAULT_LEG_K_FACTOR,
            fts_stopwords: true,
            include_scores: false,
            dialogue_k: DEFAULT_DIALOGUE_K,
            passage_chars: DEFAULT_PASSAGE_CHARS,
            max_distance: None,
            graph_weight: DEFAULT_GRAPH_WEIGHT,
            graph_seed_hits: 0,
            category_weight: DEFAULT_CATEGORY_WEIGHT,
            title_weight: DEFAULT_TITLE_WEIGHT,
            selection: crate::domain::selection::Selection::default(),
        }
    }
}

impl Ranking {
    /// Every problem with these values (empty when usable), each naming its
    /// field as in the config file's `[retrieval]` section.
    pub fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        if !(self.rrf_k.is_finite() && (0.0..=MAX_RRF_K).contains(&self.rrf_k)) {
            problems.push(format!(
                "rrf_k must be a number from 0 to {MAX_RRF_K} (got {})",
                self.rrf_k
            ));
        }
        for (name, w) in [
            ("vector_weight", self.vector_weight),
            ("keyword_weight", self.keyword_weight),
            ("graph_weight", self.graph_weight),
            ("category_weight", self.category_weight),
            ("title_weight", self.title_weight),
        ] {
            if !(w.is_finite() && w >= 0.0) {
                problems.push(format!("{name} must be a finite number >= 0 (got {w})"));
            }
        }
        if self.vector_weight == 0.0 && self.keyword_weight == 0.0 {
            problems.push("vector_weight and keyword_weight can't both be 0".into());
        }
        if !(1..=MAX_LEG_K_FACTOR).contains(&self.leg_k_factor) {
            problems.push(format!(
                "leg_k_factor must be from 1 to {MAX_LEG_K_FACTOR} (got {})",
                self.leg_k_factor
            ));
        }
        if self.dialogue_k > MAX_DIALOGUE_K {
            problems.push(format!(
                "dialogue_k must be from 0 to {MAX_DIALOGUE_K} (got {})",
                self.dialogue_k
            ));
        }
        if self.passage_chars > MAX_PASSAGE_CHARS {
            problems.push(format!(
                "passage_chars must be from 0 to {MAX_PASSAGE_CHARS} (got {})",
                self.passage_chars
            ));
        }
        if self.graph_seed_hits > MAX_GRAPH_SEED_HITS {
            problems.push(format!(
                "graph_seed_hits must be from 0 to {MAX_GRAPH_SEED_HITS} (got {})",
                self.graph_seed_hits
            ));
        }
        if let Err(e) = self.selection.validate() {
            problems.push(e.to_string());
        }
        if let Some(d) = self.max_distance
            && !(d.is_finite() && d >= 0.0)
        {
            problems.push(format!(
                "max_distance must be a finite number >= 0 (got {d})"
            ));
        }
        problems
    }
}

/// How the sleep pipeline writes what it learns from a dialogue turn
/// (`[stm]` in the config file).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Learning {
    /// Earlier turns of the same session shown to the fact extractor as
    /// context, so it can name who "she" is and what "it" refers to. 0 = the
    /// new message alone.
    pub context_turns: usize,
    /// What happens when a new fact lands near (but not on) an existing one.
    pub merge_policy: MergePolicy,
    /// Ask the extractor for the questions each fact answers, embed them with
    /// the fact and index them (`[stm] fact_questions`, default off since
    /// 0.9). Off: the extractor is not asked, a new fact alone is embedded,
    /// `enrich` does nothing. Questions already stored stay with their facts
    /// either way (embedded, indexed, kept through merges).
    pub questions: bool,
    /// Entity names already in the store shown to the extractor, so it
    /// reuses them (`[stm] extraction_known_entities`, default 20, 0 = none).
    pub known_entities: usize,
}

/// Default number of earlier turns shown to the fact extractor.
pub const DEFAULT_CONTEXT_TURNS: usize = 4;
/// Largest accepted `extraction_context_turns`.
pub const MAX_CONTEXT_TURNS: usize = 20;
/// Default number of known entities shown to the fact extractor.
pub const DEFAULT_KNOWN_ENTITIES: usize = 20;
/// Largest accepted `extraction_known_entities`.
pub const MAX_KNOWN_ENTITIES: usize = 100;

impl Default for Learning {
    fn default() -> Self {
        Self {
            context_turns: DEFAULT_CONTEXT_TURNS,
            merge_policy: MergePolicy::Refine,
            questions: false,
            known_entities: DEFAULT_KNOWN_ENTITIES,
        }
    }
}

/// What the conflict resolver does with a new fact that is similar to an
/// existing one (between the assimilation and accommodation distances).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MergePolicy {
    /// Replace the existing fact only when the new one says everything it
    /// said (a refinement); otherwise keep both. Nothing is lost.
    Refine,
    /// The new fact always replaces the existing one (the pre-0.5 rule).
    Replace,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ranking_is_valid() {
        assert!(Ranking::default().problems().is_empty());
    }

    /// The defaults chosen by the retrieval evaluation: a small `rrf_k`, and
    /// a keyword weight just above the vector's so top hits don't tie.
    #[test]
    fn default_ranking_uses_the_evaluated_values() {
        let r = Ranking::default();
        assert_eq!(r.rrf_k, 5.0);
        assert_eq!(r.vector_weight, 1.0);
        assert_eq!(r.keyword_weight, 1.05);
        assert_eq!(r.leg_k_factor, 4);
        assert!(r.fts_stopwords);
        assert!(!r.include_scores);
        assert_eq!(r.dialogue_k, 5);
        assert_eq!(r.passage_chars, 600);
        assert_eq!(r.max_distance, None);
    }

    #[test]
    fn ranking_rejects_unusable_values() {
        let bad = |f: fn(&mut Ranking)| {
            let mut r = Ranking::default();
            f(&mut r);
            r.problems()
        };
        assert_eq!(bad(|r| r.rrf_k = -1.0).len(), 1);
        assert_eq!(bad(|r| r.rrf_k = f64::NAN).len(), 1);
        assert_eq!(bad(|r| r.rrf_k = 1e9).len(), 1);
        assert_eq!(bad(|r| r.vector_weight = -0.5).len(), 1);
        assert_eq!(bad(|r| r.keyword_weight = f64::INFINITY).len(), 1);
        assert_eq!(bad(|r| r.leg_k_factor = 0).len(), 1);
        assert_eq!(bad(|r| r.leg_k_factor = MAX_LEG_K_FACTOR + 1).len(), 1);
        assert_eq!(bad(|r| r.dialogue_k = MAX_DIALOGUE_K + 1).len(), 1);
        assert_eq!(bad(|r| r.passage_chars = MAX_PASSAGE_CHARS + 1).len(), 1);
        assert_eq!(bad(|r| r.max_distance = Some(-0.1)).len(), 1);
        assert_eq!(bad(|r| r.max_distance = Some(f64::NAN)).len(), 1);
        assert!(bad(|r| r.max_distance = Some(0.4)).is_empty());
        let both_zero = bad(|r| {
            r.vector_weight = 0.0;
            r.keyword_weight = 0.0;
        });
        assert!(
            both_zero.iter().any(|p| p.contains("both be 0")),
            "{both_zero:?}"
        );
        // One leg switched off is fine (pure vector or pure keyword).
        assert!(bad(|r| r.keyword_weight = 0.0).is_empty());
        assert!(bad(|r| r.rrf_k = 0.0).is_empty());
    }
}
