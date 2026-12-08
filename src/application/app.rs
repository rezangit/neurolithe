use crate::application::retrieval::RetrievalService;
use crate::application::session_manager::{ContextWindow, SessionManager};
use crate::application::sleep::SleepWorker;
use crate::domain::models::{Episode, MemoryNode, MemoryResult, SessionId, TenantId, TimeFilter};
use crate::domain::ports::{Embedder, MemoryRepository, Models};
use anyhow::Result;
use std::sync::Arc;

/// `learning_error` reported by `push_dialogue` when no chat LLM is configured.
pub use crate::domain::ports::LLM_NOT_CONFIGURED;

pub struct NeurolitheApp {
    memory_repo: Arc<dyn MemoryRepository>,
    embedder: Arc<dyn Embedder>,
    retrieval_service: RetrievalService,
    sleep_worker: SleepWorker,
    session_manager: SessionManager,
    /// Earlier turns of a session shown to the fact extractor.
    context_turns: usize,
}

impl NeurolitheApp {
    pub fn new(
        memory_repo: Arc<dyn MemoryRepository>,
        models: Models,
        default_half_life_days: f64,
        working_half_life_days: f64,
        thresholds: &crate::domain::thresholds::Thresholds,
    ) -> Self {
        Self {
            memory_repo: memory_repo.clone(),
            embedder: models.embedder.clone(),
            retrieval_service: RetrievalService::new(models.embedder.clone(), memory_repo.clone()),
            sleep_worker: SleepWorker::new(
                memory_repo.clone(),
                models.embedder.clone(),
                models.chat.clone(),
                default_half_life_days,
                working_half_life_days,
                crate::domain::cognition::conflict_resolver::ConflictResolver::from_thresholds(
                    thresholds,
                ),
            ),
            session_manager: SessionManager::new(
                memory_repo.clone(),
                models.embedder.clone(),
                models.chat.clone(),
                crate::domain::tuning::SESSION_TOKEN_THRESHOLD,
                crate::domain::tuning::SESSION_KEEP_RECENT,
            ),
            context_turns: crate::domain::tuning::Learning::default().context_turns,
        }
    }

    /// Use `learning` (`[stm]` config) instead of the defaults.
    pub fn with_learning(mut self, learning: crate::domain::tuning::Learning) -> Self {
        self.context_turns = learning.context_turns;
        self.sleep_worker.set_merge_policy(learning.merge_policy);
        self
    }

    /// Run one STM decay sweep (age-prioritization). Scheduled periodically by
    /// the daemon (see `scheduler::run_periodic`); also callable on demand.
    pub async fn run_decay_sweep(&self) -> Result<()> {
        self.sleep_worker.run_decay_sweep().await
    }

    /// Drop `memory.command` idempotency rows older than `older_than_days`.
    /// Piggybacks on the decay sweep cadence; returns how many were removed.
    pub fn sweep_processed_commands(&self, older_than_days: i64) -> Result<usize> {
        self.memory_repo.sweep_processed_commands(older_than_days)
    }

    /// Soft reset — wipe the STM store only. The permanent LTM store lives in a
    /// separate connection/file and is untouched. Destructive.
    pub fn soft_reset(&self) -> Result<()> {
        self.memory_repo.reset_store()
    }

    /// Push dialogue to Short-Term Memory (Flow 1 from blueprint).
    /// Compresses old messages, returns optimized context window,
    /// and queues the new dialogue for background fact extraction.
    pub async fn push_dialogue(
        &self,
        tenant_id: &str,
        session_id: &str,
        new_message: &str,
        ccl: &str,
    ) -> Result<ContextWindow> {
        self.push_dialogue_at(tenant_id, session_id, new_message, ccl, None)
            .await
    }

    /// [`Self::push_dialogue`] for a turn said at `occurred_at`
    /// (`YYYY-MM-DD[...]`; `None` = now). The time is stored with the turn,
    /// returned with dialogue hits, and lets fact extraction turn relative
    /// dates into absolute ones. The session's previous turns (up to
    /// `[stm] extraction_context_turns`) are shown to the extractor as
    /// context.
    pub async fn push_dialogue_at(
        &self,
        tenant_id: &str,
        session_id: &str,
        new_message: &str,
        ccl: &str,
        occurred_at: Option<&str>,
    ) -> Result<ContextWindow> {
        let tenant = TenantId(tenant_id.to_string());
        let session = SessionId(session_id.to_string());
        let (mut ctx, episode_id) = self
            .session_manager
            .push_dialogue(&tenant, &session, new_message, ccl, occurred_at)
            .await?;

        // Learn from the new message, attributing facts to the episode it was
        // archived as (the old placeholder id 0 FK-failed every fact — ARC-1).
        // The message is already archived and buffered, so a learning failure
        // must not fail the call (a retry would store it twice — REV-1): it is
        // logged and reported in `learning_error` instead, never swallowed.
        let episode = Episode {
            id: Some(episode_id),
            tenant_id: TenantId(tenant_id.to_string()),
            session_id: SessionId(session_id.to_string()),
            raw_dialogue: new_message.to_string(),
            ccl: ccl.to_string(),
            created_at: None,
            occurred_at: occurred_at.map(str::to_string),
        };
        if !self.sleep_worker.extracts() {
            // No chat LLM configured: nothing can be extracted. Not an error —
            // the dialogue is archived — but reported so the caller knows.
            ctx.learning_error = Some(LLM_NOT_CONFIGURED.to_string());
        } else if let Err(e) = self.learn(&episode, episode_id).await {
            tracing::warn!(
                "dialogue archived as episode {episode_id}, but fact extraction failed: {e:#}"
            );
            ctx.learning_error = Some(format!("fact extraction failed: {e:#}"));
        }

        Ok(ctx)
    }

    /// Extract facts from a just-archived turn, reading it in the context of
    /// the turns before it in its session.
    async fn learn(&self, episode: &Episode, episode_id: i64) -> Result<()> {
        let context = self.memory_repo.recent_episodes(
            &episode.tenant_id,
            &episode.session_id,
            episode_id,
            self.context_turns,
        )?;
        self.sleep_worker
            .process_episode_with_context(episode, &context)
            .await
    }

    /// Stores raw memory dialogue (Episode) and extracts facts via the Sleep pipeline.
    /// Used by push_dialogue's background extraction pathway.
    pub async fn store_memory(
        &self,
        tenant_id: &str,
        session_id: &str,
        dialogue: &str,
        ccl: &str,
    ) -> Result<()> {
        let ep = Episode {
            id: None,
            tenant_id: TenantId(tenant_id.to_string()),
            session_id: SessionId(session_id.to_string()),
            raw_dialogue: dialogue.to_string(),
            ccl: ccl.to_string(),
            created_at: None,
            occurred_at: None,
        };

        let ep_id = self.memory_repo.store_episode(&ep)?;
        let mut ep_with_id = ep.clone();
        ep_with_id.id = Some(ep_id);

        self.sleep_worker.process_episode(&ep_with_id).await?;
        Ok(())
    }

    /// Store an explicit fact directly (bypasses LLM extraction) — the
    /// store_memory tool. `questions` are the questions it answers, if the
    /// caller gives any.
    pub async fn store_explicit_fact(
        &self,
        tenant_id: &str,
        fact_text: &str,
        tags: &[String],
        questions: &[String],
        ccl: &str,
    ) -> Result<()> {
        use crate::domain::fact_key;
        // The questions the caller says the fact answers: searchable with
        // it, never returned (see `domain::fact_key`).
        let questions = fact_key::clean_questions(questions);
        let embedding = self
            .embedder
            .embed_text(&fact_key::search_text(fact_text, &questions))
            .await?;
        let mut payload = serde_json::json!({ "fact": fact_text, "tags": tags });
        if !questions.is_empty() {
            payload[fact_key::QUESTIONS_KEY] = serde_json::json!(questions);
        }

        let node = MemoryNode {
            id: None,
            tenant_id: TenantId(tenant_id.to_string()),
            source_episode_id: None,
            payload,
            status: "active".into(),
            ccl: ccl.to_string(),
            is_explicit: true,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        };

        self.memory_repo.store_node(&node, &embedding)?;
        Ok(())
    }

    /// Query hybrid memory with temporal filtering and graph traversal
    pub async fn query_memory(
        &self,
        tenant_id: &str,
        query: &str,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
    ) -> Result<Vec<MemoryResult>> {
        self.retrieval_service
            .query(
                &TenantId(tenant_id.to_string()),
                query,
                time_filter,
                ccl_filter,
                crate::domain::tuning::STM_RECALL_K,
            )
            .await
    }

    pub async fn register_ccl(&self, tenant_id: &str, name: &str, description: &str) -> Result<()> {
        let def = crate::domain::models::CclDefinition {
            id: None,
            tenant_id: TenantId(tenant_id.to_string()),
            name: name.to_string(),
            description: description.to_string(),
        };
        self.memory_repo.store_ccl_definition(&def)?;
        Ok(())
    }

    pub async fn get_ccl_layers(
        &self,
        tenant_id: &str,
    ) -> Result<Vec<crate::domain::models::CclDefinition>> {
        self.memory_repo
            .get_ccl_definitions(&TenantId(tenant_id.to_string()))
    }

    /// Delete all tenant information
    pub async fn delete_tenant(&self, tenant_id: &str) -> Result<()> {
        self.memory_repo
            .delete_tenant(&TenantId(tenant_id.to_string()))
    }

    /// Export tenant data to a JSON string
    pub async fn export_tenant(&self, tenant_id: &str) -> Result<String> {
        self.memory_repo
            .export_tenant(&TenantId(tenant_id.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::models::CclDefinition;
    use crate::domain::ports::{ChatModel, ExtractedFact};
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;
    use async_trait::async_trait;

    /// Extracts one fact per dialogue (or fails, when `fail` is set).
    struct StubLlm {
        fail: bool,
    }

    #[async_trait]
    impl ChatModel for StubLlm {
        async fn extract_facts(
            &self,
            dialogue: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            if self.fail {
                anyhow::bail!("extractor down");
            }
            Ok(vec![ExtractedFact {
                fact: format!("learned: {dialogue}"),
                ccl: "reality".into(),
                tags: vec!["t".into()],
                relationships: vec![],
                questions: vec![],
                when: None,
            }])
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok("d".into())
        }
        async fn compress_context(&self, _m: &str) -> Result<String> {
            Ok("summary".into())
        }
    }

    #[async_trait]
    impl Embedder for StubLlm {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            Ok(vec![0.5, 0.1, 0.0, 0.0])
        }
    }

    fn app(fail: bool) -> NeurolitheApp {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        NeurolitheApp::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            Models::new(Arc::new(StubLlm { fail }), Some(Arc::new(StubLlm { fail }))),
            7.0,
            30.0 / 1440.0,
            &crate::domain::thresholds::Thresholds::text_embedding_004(),
        )
    }

    /// ARC-1/DEV-3/QA-1: facts extracted from pushed dialogue are persisted
    /// (the placeholder episode id 0 used to FK-fail every insert, silently).
    #[tokio::test]
    async fn push_dialogue_persists_extracted_facts() {
        let app = app(false);
        app.push_dialogue("t1", "s1", "I moved to Lyon", "reality")
            .await
            .expect("push_dialogue succeeds");

        let export: serde_json::Value =
            serde_json::from_str(&app.export_tenant("t1").await.unwrap()).unwrap();
        let facts = export["extracted_facts"].as_array().unwrap();
        assert_eq!(
            facts.len(),
            1,
            "the extracted fact must be stored: {export}"
        );
        let fact = facts[0]["fact"].as_str().unwrap();
        assert!(fact.starts_with("learned: "), "{fact}");
        assert!(fact.ends_with("I moved to Lyon"), "{fact}");
    }

    /// Records what the extractor was given.
    struct Recorder {
        inputs: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait]
    impl ChatModel for Recorder {
        async fn extract_facts(
            &self,
            dialogue: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            self.inputs.lock().unwrap().push(dialogue.to_string());
            Ok(vec![])
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok("d".into())
        }
        async fn compress_context(&self, _m: &str) -> Result<String> {
            Ok("summary".into())
        }
    }

    #[async_trait]
    impl Embedder for Recorder {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            Ok(vec![0.5, 0.1, 0.0, 0.0])
        }
    }

    /// Issue 1: the extractor reads a turn with its date and the session's
    /// previous turns (bounded by `context_turns`), never another session's.
    #[tokio::test]
    async fn extractor_sees_date_and_previous_turns() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let rec = Arc::new(Recorder {
            inputs: std::sync::Mutex::new(Vec::new()),
        });
        let app = NeurolitheApp::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            Models::new(rec.clone(), Some(rec.clone())),
            7.0,
            1.0,
            &crate::domain::thresholds::Thresholds::text_embedding_004(),
        )
        .with_learning(crate::domain::tuning::Learning {
            context_turns: 2,
            merge_policy: crate::domain::tuning::MergePolicy::Refine,
        });
        for (session, msg, at) in [
            ("s1", "Ana: I adopted a dog.", "2023-05-01"),
            ("s2", "Other session line", "2023-05-02"),
            ("s1", "Ben: What is its name?", "2023-05-07"),
            (
                "s1",
                "Ana: Rex. We went to the beach last Saturday.",
                "2023-05-08",
            ),
        ] {
            app.push_dialogue_at("t", session, msg, "reality", Some(at))
                .await
                .unwrap();
        }
        let last = rec.inputs.lock().unwrap().last().unwrap().clone();
        assert!(last.starts_with("Message date: 2023-05-08"), "{last}");
        assert!(
            last.contains("[2023-05-01] Ana: I adopted a dog."),
            "{last}"
        );
        assert!(
            last.contains("[2023-05-07] Ben: What is its name?"),
            "{last}"
        );
        assert!(!last.contains("Other session"), "{last}");
        assert!(last.ends_with("Ana: Rex. We went to the beach last Saturday."));

        let app = app.with_learning(crate::domain::tuning::Learning {
            context_turns: 0,
            merge_policy: crate::domain::tuning::MergePolicy::Refine,
        });
        app.push_dialogue_at("t", "s1", "Ana: bye", "reality", None)
            .await
            .unwrap();
        let last = rec.inputs.lock().unwrap().last().unwrap().clone();
        assert!(!last.contains(crate::domain::extraction::CONTEXT_HEADING));
    }

    /// REV-1: an extraction failure after the message is archived still returns
    /// the context window (success) and reports it in `learning_error` — so a
    /// client never retries and archives the message twice.
    #[tokio::test]
    async fn push_dialogue_reports_learning_error_without_failing() {
        let app = app(true);
        let ctx = app
            .push_dialogue("t1", "s1", "hello", "reality")
            .await
            .expect("archiving succeeded, so the call succeeds");
        assert_eq!(ctx.recent_messages, vec!["hello".to_string()]);
        let err = ctx
            .learning_error
            .clone()
            .expect("learning failure is reported");
        assert!(err.contains("extractor down"), "{err}");

        let json = serde_json::to_value(&ctx).unwrap();
        assert!(
            json["learning_error"]
                .as_str()
                .unwrap()
                .contains("extractor down")
        );
    }

    /// Success responses carry no `learning_error` key at all.
    #[tokio::test]
    async fn push_dialogue_success_has_no_learning_error() {
        let app = app(false);
        let ctx = app
            .push_dialogue("t1", "s1", "hi", "reality")
            .await
            .unwrap();
        assert!(ctx.learning_error.is_none());
        let json = serde_json::to_value(&ctx).unwrap();
        assert!(json.get("learning_error").is_none());
    }

    /// REV-1: with no LLM at all (chat and embeddings fail), the message is
    /// still archived and the context window is still returned.
    #[tokio::test]
    async fn push_dialogue_without_llm_still_returns_context() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let app = NeurolitheApp::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            Models::embed_only(Arc::new(NoLlm)),
            7.0,
            30.0 / 1440.0,
            &crate::domain::thresholds::Thresholds::text_embedding_004(),
        );
        let ctx = app
            .push_dialogue("t1", "s1", "remember this", "reality")
            .await
            .expect("no LLM must not fail an archived push");
        assert_eq!(ctx.recent_messages, vec!["remember this".to_string()]);
        assert!(ctx.relevant_facts.is_empty());
        assert_eq!(ctx.learning_error.as_deref(), Some(LLM_NOT_CONFIGURED));
        assert!(!ctx.warnings.is_empty(), "the failed recall is reported");
    }

    /// Every call fails, like an unconfigured provider.
    struct NoLlm;

    #[async_trait]
    impl Embedder for NoLlm {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            anyhow::bail!("LLM not configured")
        }
    }

    /// Extracts the dialogue itself as one fact; "alpha …" embeds at E and
    /// "beta …" at L2 0.25 from it.
    struct TwoFacts;

    #[async_trait]
    impl ChatModel for TwoFacts {
        async fn extract_facts(
            &self,
            dialogue: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            // The new message is the input's last line.
            let message = dialogue.lines().last().unwrap_or_default();
            Ok(vec![ExtractedFact {
                fact: message.to_string(),
                ccl: "reality".into(),
                tags: vec![],
                relationships: vec![],
                questions: vec![],
                when: None,
            }])
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok("d".into())
        }
        async fn compress_context(&self, _m: &str) -> Result<String> {
            Ok("summary".into())
        }
    }

    #[async_trait]
    impl Embedder for TwoFacts {
        async fn embed_text(&self, t: &str) -> Result<Vec<f32>> {
            Ok(if t.contains("beta") {
                vec![1.0, 0.25, 0.0, 0.0]
            } else {
                vec![1.0, 0.0, 0.0, 0.0]
            })
        }
    }

    async fn facts_after_two_pushes(accommodation: f64) -> usize {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let thresholds = crate::domain::thresholds::Thresholds::resolve(
            "unknown:model",
            crate::domain::thresholds::ThresholdOverrides {
                placement_max_distance: None,
                placement_min_margin: None,
                assimilation: Some(0.1),
                accommodation: Some(accommodation),
            },
        )
        .unwrap()
        .0;
        let app = NeurolitheApp::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            Models::new(Arc::new(TwoFacts), Some(Arc::new(TwoFacts))),
            7.0,
            1.0,
            &thresholds,
        )
        // `Replace` merges on distance alone, which is what this test checks.
        .with_learning(crate::domain::tuning::Learning {
            context_turns: 4,
            merge_policy: crate::domain::tuning::MergePolicy::Replace,
        });
        app.push_dialogue("t", "s", "alpha fact", "reality")
            .await
            .unwrap();
        app.push_dialogue("t", "s", "beta fact", "reality")
            .await
            .unwrap();
        let export: serde_json::Value =
            serde_json::from_str(&app.export_tenant("t").await.unwrap()).unwrap();
        export["extracted_facts"].as_array().unwrap().len()
    }

    /// The thresholds passed to the app reach the sleep worker's conflict
    /// resolver: two facts 0.25 apart merge under accommodation 0.35 but stay
    /// separate under 0.20.
    #[tokio::test]
    async fn thresholds_reach_the_sleep_workers_resolver() {
        assert_eq!(facts_after_two_pushes(0.35).await, 1, "merged");
        assert_eq!(facts_after_two_pushes(0.20).await, 2, "kept apart");
    }
}
