use crate::domain::cognition::conflict_resolver::{AdaptationResult, ConflictResolver};
use crate::domain::decay::DecayEngine;
use crate::domain::fact_key;
use crate::domain::ports::{
    ChatModel, Embedder, ExtractedFact, LLM_NOT_CONFIGURED, MemoryRepository,
};
use anyhow::Result;
use std::sync::Arc;

/// At most this many facts are accepted from one extraction.
pub const MAX_FACTS_PER_EXTRACTION: usize = 32;
/// At most this many relationships are accepted from one extraction, in total
/// across its facts.
pub const MAX_RELATIONSHIPS_PER_EXTRACTION: usize = 32;

/// Truncate an extraction to [`MAX_FACTS_PER_EXTRACTION`] facts and
/// [`MAX_RELATIONSHIPS_PER_EXTRACTION`] relationships (kept in order), logging
/// when anything is dropped.
fn cap_extraction(facts: &mut Vec<ExtractedFact>, episode_id: Option<i64>) {
    let total_facts = facts.len();
    facts.truncate(MAX_FACTS_PER_EXTRACTION);

    let mut budget = MAX_RELATIONSHIPS_PER_EXTRACTION;
    let mut dropped_rels = 0;
    for fact in facts.iter_mut() {
        let keep = fact.relationships.len().min(budget);
        dropped_rels += fact.relationships.len() - keep;
        fact.relationships.truncate(keep);
        budget -= keep;
    }

    let dropped_facts = total_facts - facts.len();
    if dropped_facts > 0 || dropped_rels > 0 {
        tracing::warn!(
            "extraction capped for episode {episode_id:?}: dropped {dropped_facts} fact(s), {dropped_rels} relationship(s)"
        );
    }
}

/// The payload of an extracted fact said at `said_at`, and the text it is
/// embedded by. A time expression is anchored in the fact text (see
/// [`crate::domain::when`]), but the embedded text is the fact as extracted,
/// without the annotation; the fact's questions are kept apart from its
/// text, searchable but never returned (see [`crate::domain::fact_key`]).
fn fact_payload(fact: &ExtractedFact, said_at: &str) -> (serde_json::Value, String) {
    let (text, when) = match fact.when.as_deref() {
        Some(phrase) => crate::domain::when::anchor_fact(&fact.fact, phrase, said_at),
        None => (fact.fact.clone(), None),
    };
    let questions = fact_key::clean_questions(&fact.questions);
    let key = fact_key::search_text(fact.fact.trim(), &questions);
    let mut payload = serde_json::json!({ "fact": text, "tags": fact.tags });
    if !questions.is_empty() {
        payload[fact_key::QUESTIONS_KEY] = serde_json::json!(questions);
    }
    if let Some(when) = when {
        payload["when"] = when;
    }
    (payload, key)
}

pub struct SleepWorker {
    memory_repo: Arc<dyn MemoryRepository>,
    embedder: Arc<dyn Embedder>,
    /// Extracts facts; `None` = no chat model (episodes can't be processed).
    chat: Option<Arc<dyn ChatModel>>,
    decay_engine: DecayEngine,
    conflict_resolver: ConflictResolver,
    /// Ask the extractor for questions (`Learning::questions`).
    questions: bool,
    /// Known entities shown to the extractor (`Learning::known_entities`).
    known_entities: usize,
}

impl SleepWorker {
    pub fn new(
        memory_repo: Arc<dyn MemoryRepository>,
        embedder: Arc<dyn Embedder>,
        chat: Option<Arc<dyn ChatModel>>,
        default_half_life_days: f64,
        working_half_life_days: f64,
        conflict_resolver: ConflictResolver,
    ) -> Self {
        Self {
            memory_repo,
            embedder,
            chat,
            decay_engine: DecayEngine::with_half_lives(
                default_half_life_days,
                working_half_life_days,
            ),
            conflict_resolver,
            questions: crate::domain::tuning::Learning::default().questions,
            known_entities: crate::domain::tuning::DEFAULT_KNOWN_ENTITIES,
        }
    }

    /// Write what is learned as `learning` says (merge policy, questions,
    /// known entities shown to the extractor).
    pub fn set_learning(&mut self, learning: crate::domain::tuning::Learning) {
        self.conflict_resolver.merge_policy = learning.merge_policy;
        self.questions = learning.questions;
        self.known_entities = learning.known_entities;
    }

    /// Use `policy` when a new fact is similar to an existing one.
    pub fn set_merge_policy(&mut self, policy: crate::domain::tuning::MergePolicy) {
        self.conflict_resolver.merge_policy = policy;
    }

    /// Whether episodes can be processed (a chat model extracts the facts).
    pub fn extracts(&self) -> bool {
        self.chat.is_some()
    }

    /// Triggers the background decay process across the database
    pub async fn run_decay_sweep(&self) -> Result<()> {
        self.memory_repo.sweep_decay(&self.decay_engine)?;
        Ok(())
    }

    /// Processes un-extracted episodes using the full Sleep pipeline:
    /// 1. Extract facts (with relationships + temporal bounds)
    /// 2. For each fact, run Tri-Modal Conflict Resolution
    /// 3. Create edges for any extracted relationships
    ///
    /// Fails with [`LLM_NOT_CONFIGURED`] without a chat model.
    pub async fn process_episode(&self, episode: &crate::domain::models::Episode) -> Result<()> {
        self.process_episode_with_context(episode, &[]).await
    }

    /// [`Self::process_episode`], with the session's earlier turns (oldest
    /// first) shown to the extractor as context. The extractor also gets the
    /// date the turn was said (`occurred_at`, else today), to resolve
    /// relative dates.
    pub async fn process_episode_with_context(
        &self,
        episode: &crate::domain::models::Episode,
        context: &[crate::domain::models::Episode],
    ) -> Result<()> {
        let Some(chat) = self.chat.as_ref() else {
            anyhow::bail!(LLM_NOT_CONFIGURED);
        };
        let valid_ccls = self.memory_repo.get_ccl_definitions(&episode.tenant_id)?;
        let said_at = episode
            .occurred_at
            .clone()
            .unwrap_or_else(crate::domain::extraction::today_utc);
        let input =
            crate::domain::extraction::extractor_input(&episode.raw_dialogue, &said_at, context);
        // The entities already stored that this turn may mention, so the
        // extractor reuses their names (B1).
        let known = if self.known_entities > 0 {
            let mut text = episode.raw_dialogue.clone();
            for turn in context {
                text.push('\n');
                text.push_str(&turn.raw_dialogue);
            }
            self.memory_repo
                .known_entities(&episode.tenant_id, &text, self.known_entities)?
        } else {
            Vec::new()
        };
        let input = crate::domain::extraction::with_known_entities(&input, &known);
        let options = crate::domain::ports::ExtractionOptions {
            questions: self.questions,
        };
        let mut extracted_facts = chat
            .extract_facts_with(&input, &valid_ccls, &options)
            .await?;
        if !self.questions {
            for fact in &mut extracted_facts {
                fact.questions.clear();
            }
        }

        // Bound the work one message can trigger: every fact and relationship
        // costs an embedding call plus writes (REV-2 / SEC-12).
        cap_extraction(&mut extracted_facts, episode.id);

        let mut known_ccl_names: std::collections::HashSet<String> =
            valid_ccls.into_iter().map(|c| c.name).collect();

        // A relative time phrase is anchored only if it was said: in the turn or the
        // context the extractor read. A made-up phrase would date the fact
        // wrongly; the fact keeps its text but gets no dates.
        let said_text = {
            let mut t = episode.raw_dialogue.clone();
            for turn in context {
                t.push('\n');
                t.push_str(&turn.raw_dialogue);
            }
            t
        };
        for mut fact in extracted_facts {
            if fact
                .when
                .as_deref()
                .is_some_and(|w| !crate::domain::when::said_in(w, &said_text))
            {
                tracing::debug!("time phrase {:?} not in the turn: not anchored", fact.when);
                fact.when = None;
            }
            if !known_ccl_names.contains(&fact.ccl) {
                let context = format!("Fact: {}", fact.fact);
                let desc = chat
                    .generate_ccl_description(&fact.ccl, &context)
                    .await
                    .unwrap_or_else(|_| "Auto-generated cognitive layer".to_string());
                let new_def = crate::domain::models::CclDefinition {
                    id: None,
                    tenant_id: episode.tenant_id.clone(),
                    name: fact.ccl.clone(),
                    description: desc,
                };
                self.memory_repo.store_ccl_definition(&new_def)?;
                known_ccl_names.insert(fact.ccl.clone());
            }
            let (payload, key) = fact_payload(&fact, &said_at);
            let embedding = self.embedder.embed_text(&key).await?;

            // Tri-Modal Conflict Resolution
            let source_node_id = match self.conflict_resolver.resolve(
                &self.memory_repo,
                &embedding,
                &episode.tenant_id,
                &payload,
            )? {
                AdaptationResult::Assimilated(existing_id) => {
                    // Fact already exists, support was boosted
                    existing_id
                }
                AdaptationResult::AccommodatedModify(existing_id) => {
                    // Similar fact was updated with merged payload
                    existing_id
                }
                AdaptationResult::AccommodateCreate => {
                    // No match — create a new node
                    let node = crate::domain::models::MemoryNode {
                        id: None,
                        tenant_id: episode.tenant_id.clone(),
                        source_episode_id: episode.id,
                        payload: payload.clone(),
                        status: "active".into(),
                        ccl: fact.ccl.clone(),
                        is_explicit: false,
                        support_count: 1,
                        relevance_score: 1.0,
                        context_key: None,
                    };
                    self.memory_repo.store_node(&node, &embedding)?
                }
            };

            // Link the fact to what it mentions and when it happened: the
            // shared nodes of the fact graph (see `domain::graph`). An entity
            // is found by its key, not embedded.
            for rel in &fact.relationships {
                self.memory_repo.link_entity(
                    &episode.tenant_id,
                    source_node_id,
                    &crate::domain::ports::EntityLink {
                        label: rel.label.clone(),
                        name: rel.target_entity.clone(),
                        entity_type: crate::domain::graph::entity_type(rel.entity_type.as_deref()),
                        relation: rel.relation.clone(),
                        ccl: fact.ccl.clone(),
                        valid_from: rel.valid_from.clone(),
                        valid_until: rel.valid_until.clone(),
                    },
                )?;
            }
            if let Some(when) = payload.get("when")
                && let (Some(from), Some(to)) = (
                    when.get("from").and_then(|v| v.as_str()),
                    when.get("to").and_then(|v| v.as_str()),
                )
            {
                self.memory_repo.link_period(
                    &episode.tenant_id,
                    source_node_id,
                    from,
                    to,
                    &fact.ccl,
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::models::{CclDefinition, Episode, SessionId, TenantId};
    use crate::domain::ports::ExtractedRelationship;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn extracted(fact: &str, questions: &[&str], when: Option<&str>) -> ExtractedFact {
        ExtractedFact {
            fact: fact.into(),
            ccl: "reality".into(),
            tags: vec!["plan".into()],
            relationships: vec![],
            questions: questions.iter().map(|q| q.to_string()).collect(),
            when: when.map(str::to_string),
        }
    }

    /// The questions go in the payload and the embedded text, not the fact;
    /// a time expression is anchored in the fact by code, and left out of the
    /// embedded text.
    #[test]
    fn fact_payload_keys_and_anchors() {
        let (payload, key) = fact_payload(
            &extracted(
                "Ana went hiking two weekends ago.",
                &["Where did Ana go hiking?", " "],
                Some("two weekends ago"),
            ),
            "2023-07-17",
        );
        let fact = payload["fact"].as_str().unwrap();
        assert!(
            fact.ends_with("(\"two weekends ago\", said 2023-07-17 = 2023-07-08 to 2023-07-09)."),
            "{fact}"
        );
        assert_eq!(
            payload["questions"],
            serde_json::json!(["Where did Ana go hiking?"])
        );
        assert_eq!(payload["when"]["from"], "2023-07-08");
        // The annotation is returned, not embedded (A3).
        assert_eq!(
            key,
            "Ana went hiking two weekends ago. (Answers: Where did Ana go hiking?)"
        );
        assert_eq!(fact_key::payload_search_text(&payload), key);

        let (payload, key) = fact_payload(&extracted("Ana paints.", &[], None), "2023-07-17");
        assert_eq!(
            payload,
            serde_json::json!({"fact": "Ana paints.", "tags": ["plan"]})
        );
        assert_eq!(key, "Ana paints.");
    }

    /// Extracts 100 facts with 5 relationships each; counts embedding calls.
    struct FloodLlm {
        embeds: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ChatModel for FloodLlm {
        async fn extract_facts(
            &self,
            _d: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            Ok((0..100)
                .map(|i| ExtractedFact {
                    fact: format!("fact {i}"),
                    ccl: "reality".into(),
                    tags: vec![],
                    questions: vec![],
                    when: None,
                    relationships: (0..5)
                        .map(|j| ExtractedRelationship {
                            label: None,
                            target_entity: format!("entity {i}-{j}"),
                            relation: "rel".into(),
                            ccl: "reality".into(),
                            valid_from: None,
                            valid_until: None,
                            entity_type: None,
                        })
                        .collect(),
                })
                .collect())
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok("d".into())
        }
        async fn compress_context(&self, _m: &str) -> Result<String> {
            Ok(String::new())
        }
    }

    #[async_trait::async_trait]
    impl Embedder for FloodLlm {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            let n = self.embeds.fetch_add(1, Ordering::SeqCst);
            // Distinct, well-separated vectors so nothing merges.
            Ok(vec![n as f32, 1.0, 0.0, 0.0])
        }
    }

    /// REV-2: one message can trigger at most MAX_FACTS + MAX_RELATIONSHIPS
    /// embedding calls, however much the extractor returns.
    #[tokio::test]
    async fn extraction_is_capped() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let repo: Arc<dyn MemoryRepository> = Arc::new(SqliteMemoryRepository::new(conn));
        let llm = Arc::new(FloodLlm {
            embeds: AtomicUsize::new(0),
        });
        let worker = SleepWorker::new(
            repo.clone(),
            llm.clone(),
            Some(llm.clone()),
            7.0,
            1.0,
            ConflictResolver::new(),
        );
        let tenant = TenantId("t".into());
        let ep = repo
            .store_episode(&Episode {
                id: None,
                tenant_id: tenant.clone(),
                session_id: SessionId("s".into()),
                raw_dialogue: "a flood".into(),
                ccl: "reality".into(),
                created_at: None,
                occurred_at: None,
            })
            .unwrap();
        let episode = Episode {
            id: Some(ep),
            tenant_id: tenant,
            session_id: SessionId("s".into()),
            raw_dialogue: "a flood".into(),
            ccl: "reality".into(),
            created_at: None,
            occurred_at: None,
        };

        worker.process_episode(&episode).await.unwrap();

        // One embedding per fact; entities are linked by key, not embedded.
        assert_eq!(llm.embeds.load(Ordering::SeqCst), MAX_FACTS_PER_EXTRACTION);
    }
}
