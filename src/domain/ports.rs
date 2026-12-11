use crate::domain::models::{
    Edge, Episode, MemoryNode, MemoryResult, RecallOptions, TenantId, TimeFilter,
};
use anyhow::Result;
use std::sync::Arc;

/// What hydrating one document did to its STM fact
/// ([`MemoryRepository::hydrate_document`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hydrated {
    /// The fact was active; it was reinforced.
    Refreshed,
    /// The fact had faded to archived; it is active again.
    Revived,
    /// The document had no fact; one was made from its leaf.
    Created,
}

/// A fact's link to an entity it mentions (see `domain::graph`).
#[derive(Debug, Clone, PartialEq)]
pub struct EntityLink {
    /// The entity's name as written.
    pub name: String,
    /// One of `domain::graph::ENTITY_TYPES`.
    pub entity_type: &'static str,
    /// How the fact involves it: one of `domain::graph::RELATIONS`, or
    /// free text mapped to one (`domain::graph::canonical_relation`); empty
    /// reads as `about`.
    pub relation: String,
    /// The extractor's own wording of the relation, kept on the edge.
    pub label: Option<String>,
    pub ccl: String,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
}

/// An entity node already in the store, as shown to the fact extractor.
#[derive(Debug, Clone, PartialEq)]
pub struct KnownEntity {
    pub name: String,
    pub entity_type: String,
}

/// The shape of a tenant's fact graph (for `eval` and inspection).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct GraphShape {
    pub entity_nodes: usize,
    pub period_nodes: usize,
    pub edges: usize,
    /// Entity nodes with exactly one edge: they connect nothing.
    pub single_edge_entities: usize,
    pub relation_names: usize,
    /// Entity → wider-group edges.
    pub group_edges: usize,
    /// For each entity node, how many facts link to it, largest first.
    pub facts_per_entity: Vec<usize>,
    /// Each fact's linked entity names (facts only, not documents), in
    /// fact id order: what the fact can be reached through.
    pub fact_entities: Vec<Vec<String>>,
}

pub trait MemoryRepository {
    /// Store a CCL definition in the registry
    fn store_ccl_definition(&self, definition: &crate::domain::models::CclDefinition)
    -> Result<()>;

    /// Retrieve all configured CCL definitions for a tenant
    fn get_ccl_definitions(
        &self,
        tenant_id: &TenantId,
    ) -> Result<Vec<crate::domain::models::CclDefinition>>;

    /// Store raw episodic dialogue
    fn store_episode(&self, episode: &Episode) -> Result<i64>;

    /// Index a stored episode's vector so dialogue recall can find it by
    /// meaning. An empty or all-zero vector is not indexed.
    fn index_episode(&self, episode_id: i64, embedding: &[f32]) -> Result<()>;

    /// The `limit` episodes of a session stored just before `before_id`,
    /// oldest first: the context the fact extractor reads a new turn in.
    fn recent_episodes(
        &self,
        tenant_id: &TenantId,
        session_id: &crate::domain::models::SessionId,
        before_id: i64,
        limit: usize,
    ) -> Result<Vec<Episode>>;

    /// One stored dialogue turn, if it exists.
    fn get_episode(&self, episode_id: i64) -> Result<Option<Episode>>;

    /// Every fact's text and the dialogue turn it was first taken from
    /// (`None` for facts with no turn), entities and other graph anchors
    /// left out. For evaluation: maps a recalled fact back to its turn.
    fn fact_sources(&self, tenant_id: &TenantId) -> Result<Vec<(String, Option<i64>)>>;

    /// The graph's size for a tenant: (entity and period nodes, edges).
    fn graph_stats(&self, tenant_id: &TenantId) -> Result<(usize, usize)>;

    /// Link a fact to an entity: the entity node with the same key (see
    /// `domain::graph::entity_key`), created when new; one edge per
    /// (fact, entity, relation).
    fn link_entity(&self, tenant_id: &TenantId, fact_id: i64, link: &EntityLink) -> Result<()>;

    /// Entities already in the store that `text` plausibly mentions (half
    /// or more of an entity's name words are in it), most connected first,
    /// then the most connected others, at most `limit` in all: what the fact
    /// extractor is shown so it reuses their names.
    fn known_entities(
        &self,
        tenant_id: &TenantId,
        text: &str,
        limit: usize,
    ) -> Result<Vec<KnownEntity>>;

    /// Entities whose every name word is in `text` (see
    /// `domain::graph::key_words`), for linking a fact stored without
    /// extraction.
    fn entities_named_in(&self, tenant_id: &TenantId, text: &str) -> Result<Vec<KnownEntity>>;

    /// Counts describing the tenant's fact graph.
    fn graph_shape(&self, tenant_id: &TenantId) -> Result<GraphShape>;

    /// Link a fact to the periods (months, or years for a long range) its
    /// date range `from`..`to` (`YYYY-MM-DD`) falls in.
    fn link_period(
        &self,
        tenant_id: &TenantId,
        fact_id: i64,
        from: &str,
        to: &str,
        ccl: &str,
    ) -> Result<()>;

    /// Active plain facts with no questions yet (see `domain::fact_key`),
    /// oldest first: what `neurolithe enrich` backfills. Entities, turns,
    /// subjects and document facts are left out.
    fn facts_without_questions(&self, tenant_id: &TenantId) -> Result<Vec<MemoryNode>>;

    /// Document facts (any status) not yet linked to their subjects: no
    /// `subjects` key in the payload (see `domain::subjects::SUBJECTS_KEY`).
    fn documents_without_subjects(&self, tenant_id: &TenantId) -> Result<Vec<MemoryNode>>;

    /// Link a document fact to its subjects (relation `about`) and record
    /// their names in its payload, as one change. Its text, vector,
    /// support and relevance are left alone.
    fn set_document_subjects(
        &self,
        tenant_id: &TenantId,
        fact_id: i64,
        subjects: &[crate::domain::subjects::Subject],
    ) -> Result<()>;

    /// Replace a node's payload and vector together, leaving its support and
    /// relevance as they are (adding search keys is not a use of the fact).
    fn set_search_key(
        &self,
        node_id: i64,
        payload: &serde_json::Value,
        embedding: &[f32],
    ) -> Result<()>;

    /// Dialogue turns matching a query (fused vector + keyword search over
    /// the episodes), best first, at most `limit`; each a [`MemoryResult`]
    /// with `source = "dialogue"`.
    #[allow(clippy::too_many_arguments)]
    fn search_episodes(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>>;

    /// Store a structured fact (Node) along with its embedding
    fn store_node(&self, node: &MemoryNode, embedding: &[f32]) -> Result<i64>;

    /// Store a relationship edge between two nodes
    fn store_edge(&self, edge: &Edge) -> Result<()>;

    /// Search via hybrid (Vector + FTS) search
    fn hybrid_search(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        limit: usize,
    ) -> Result<Vec<MemoryNode>>;

    /// Full hybrid search with 1-hop graph traversal and temporal filtering (blueprint spec)
    fn query_with_graph(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
    ) -> Result<Vec<MemoryResult>> {
        self.query_facts(
            query_text,
            query_embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
            &RecallOptions::default(),
        )
    }

    /// [`Self::query_with_graph`] with per-call options: a relevance cutoff
    /// and per-hit vector distances.
    #[allow(clippy::too_many_arguments)]
    fn query_facts(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>>;

    /// Recency-ordered working-memory read (STM-WORKING-MEMORY slice 3): the
    /// most-recently-touched **active** notes in one tenant + `context_key`,
    /// newest first. No embedding hop — the cheap, always-works backbone of
    /// RECALL. Scoped to `context_key`, so NULL-context knowledge facts and
    /// other contexts/threads are excluded; `ccl_filter` narrows further (empty
    /// = any layer). Does **not** boost — orientation is passive; only facts the
    /// agent actually uses get reinforced.
    fn recent_in_context(
        &self,
        tenant_id: &TenantId,
        ccl_filter: &[String],
        context_key: &str,
        limit: usize,
    ) -> Result<Vec<MemoryResult>>;

    /// Boost relevance score back to 1.0 on read (blueprint: reading resets decay)
    fn boost_relevance(&self, node_ids: &[i64]) -> Result<()>;

    /// Find an existing active `working` **subject** node for a `dataId` in one
    /// tenant + thread (STM-GRAPH): a graph anchor reused across the session's
    /// turns so they connect through it. `None` if none exists yet.
    fn find_working_subject(
        &self,
        tenant_id: &TenantId,
        context_key: &str,
        data_id: &str,
    ) -> Result<Option<i64>>;

    /// Find active nodes of one tenant within `threshold` vector distance of
    /// `embedding`, nearest first, each paired with its distance (for conflict
    /// resolution). Returns at most `limit` nodes.
    fn find_similar_nodes(
        &self,
        embedding: &[f32],
        tenant_id: &TenantId,
        threshold: f64,
        limit: usize,
    ) -> Result<Vec<(MemoryNode, f64)>>;

    /// Reinforce a node (support_count + 1, relevance back to 1.0), optionally
    /// replacing its payload. The payload must keep the same fact text — the
    /// stored embedding is left untouched. Use [`Self::update_node_content`]
    /// when the text changes.
    fn update_node_support(
        &self,
        node_id: i64,
        new_payload: Option<&serde_json::Value>,
    ) -> Result<()>;

    /// Replace a node's payload **and** its embedding atomically (reinforcing
    /// it like [`Self::update_node_support`]). Used when a merge changes the
    /// fact text, so the vector keeps describing what the node now says.
    fn update_node_content(
        &self,
        node_id: i64,
        payload: &serde_json::Value,
        embedding: &[f32],
    ) -> Result<()>;

    /// Delete all data for a given tenant
    fn delete_tenant(&self, tenant_id: &TenantId) -> Result<()>;

    /// Export all data for a given tenant as structured JSON string
    fn export_tenant(&self, tenant_id: &TenantId) -> Result<String>;

    /// Apply decay sweep across all active memory nodes
    fn sweep_decay(&self, engine: &crate::domain::decay::DecayEngine) -> Result<()>;

    /// Wipe every record in this store, keeping the schema intact.
    ///
    /// Used by V2 reset: a soft reset wipes the STM store only (this call on
    /// the STM connection); LTM lives in a separate connection/file and is
    /// untouched. All tenants and CCL layers are cleared.
    fn reset_store(&self) -> Result<()>;

    /// Delete STM nodes carrying a given `dataId` in their payload (and their
    /// vectors/edges). Used by the feeder's tombstone path to forget a document
    /// from working memory. Best-effort: the conflict resolver may have merged a
    /// document into a shared node, in which case nothing distinct remains here.
    fn delete_nodes_by_data_id(&self, data_id: &str) -> Result<()>;

    /// The **document facts** for a `dataId`: nodes whose payload carries that
    /// `dataId` and no graph `kind` (so working-memory `subject` anchors and
    /// turns about the document are excluded), any status, oldest first.
    /// Normally at most one; the Kafka ingest uses it to detect a redelivery.
    fn find_document_nodes(&self, data_id: &str) -> Result<Vec<MemoryNode>>;

    /// Upsert a document fact: in **one transaction**, delete every document
    /// fact for `data_id` (see [`Self::find_document_nodes`]; their vectors
    /// and edges too) and store `node` with `embedding`. Returns the new id.
    fn replace_document_node(
        &self,
        data_id: &str,
        node: &MemoryNode,
        embedding: &[f32],
    ) -> Result<i64>;

    /// Bring a document's fact back into working memory (hydration), in one
    /// transaction:
    ///
    /// - an **active** document fact is reinforced (score 1.0, decay clock
    ///   restarted) and gets `embedding` as its vector if it has none;
    /// - an **archived** one is revived: active again, score 1.0, its vector
    ///   restored from `embedding` (archiving dropped it);
    /// - with **no** document fact, `fallback` is stored with `embedding`.
    ///
    /// The default refuses, so a wrapper that doesn't forward it fails loudly.
    fn hydrate_document(
        &self,
        _data_id: &str,
        _fallback: &MemoryNode,
        _embedding: &[f32],
    ) -> Result<Hydrated> {
        anyhow::bail!("this STM repository does not support hydration")
    }

    /// CT-scan statistics for the STM store (slice 9).
    fn stm_stats(&self) -> Result<StmStats>;

    /// List STM facts (most-relevant first) for introspection, with pagination
    /// (`limit`/`offset`), an optional status filter (`active`/`archived`), and
    /// an optional case-insensitive substring filter on the fact text
    /// (`contains`) so a client can find facts without pulling the whole store
    /// (field-report §5).
    fn list_node_summaries(
        &self,
        limit: usize,
        offset: usize,
        status: Option<&str>,
        contains: Option<&str>,
    ) -> Result<Vec<StmNodeSummary>>;

    /// How many STM nodes carry a given `dataId` (for the `inspect` tool's `trace` view).
    fn count_by_data_id(&self, data_id: &str) -> Result<i64>;

    /// Idempotency: has a `memory.command` with this `commandId` already been
    /// applied? Guards against Kafka at-least-once redelivery of writes.
    fn is_command_processed(&self, command_id: &str) -> Result<bool>;

    /// Record a `commandId` as applied (no-op if already present).
    fn mark_command_processed(&self, command_id: &str) -> Result<()>;

    /// Delete idempotency rows older than `older_than_days`; returns how many
    /// were removed. Called from the periodic sweep.
    fn sweep_processed_commands(&self, older_than_days: i64) -> Result<usize>;
}

/// Which embedder produced a store's vectors. Recorded in each store's `meta`
/// table; a store embedded by a different model or at a different dimension
/// cannot be searched with the current embedder and must be re-embedded
/// (`neurolithe reembed`). `dim` is what the embedder actually outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingIdentity {
    pub provider: String,
    pub model: String,
    pub dim: usize,
}

/// A single STM fact, flattened for the introspection CT scan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StmNodeSummary {
    pub fact: String,
    pub status: String,
    pub relevance_score: f64,
    pub support_count: i32,
    pub ccl: String,
    pub last_accessed_at: Option<String>,
    pub data_id: Option<String>,
}

/// A snapshot of STM health for the metrics CT scan.
#[derive(Debug, Clone, PartialEq)]
pub struct StmStats {
    pub active_nodes: i64,
    pub archived_nodes: i64,
    /// Mean relevance over active nodes (0.0 if none).
    pub avg_relevance: f64,
    /// Active-node counts bucketed by relevance into 5 bins
    /// ([0,0.2),[0.2,0.4),[0.4,0.6),[0.6,0.8),[0.8,1.0]).
    pub decay_histogram: Vec<i64>,
    pub db_size_bytes: i64,
}

use serde::{Deserialize, Serialize};

pub fn default_ccl() -> String {
    "reality".to_string()
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExtractedFact {
    pub fact: String,
    #[serde(default = "default_ccl")]
    pub ccl: String,
    pub tags: Vec<String>,
    #[serde(default)]
    pub relationships: Vec<ExtractedRelationship>,
    /// Short questions this fact answers, written with the earlier turns in
    /// view (so a reply carries the question it replied to). Searchable, not
    /// returned; see `domain::fact_key`. Missing or `null` = none.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub questions: Vec<String>,
    /// The relative time expression of the fact exactly as said ("two
    /// weekends ago"), left for code to anchor; see `domain::when`.
    #[serde(default)]
    pub when: Option<String>,
}

/// A missing, `null` or malformed list is an empty one: a bad `questions`
/// value must not lose the whole extraction.
fn null_as_empty<'de, D>(d: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(match v {
        serde_json::Value::Array(items) => items
            .into_iter()
            .filter_map(|i| i.as_str().map(str::to_string))
            .collect(),
        serde_json::Value::String(s) => vec![s],
        _ => Vec::new(),
    })
}

/// A date the model wrote as a string or a bare number (`2020`); anything
/// else is none. A malformed date must not lose the whole extraction.
fn loose_date<'de, D>(d: D) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match serde_json::Value::deserialize(d)? {
        serde_json::Value::String(s) => Some(s),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    })
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExtractedRelationship {
    pub target_entity: String,
    pub relation: String,
    #[serde(default = "default_ccl")]
    pub ccl: String,
    #[serde(default, deserialize_with = "loose_date")]
    pub valid_from: Option<String>,
    #[serde(default, deserialize_with = "loose_date")]
    pub valid_until: Option<String>,
    /// What kind of thing the target is (see `domain::graph::ENTITY_TYPES`);
    /// missing or unknown reads as `thing`.
    #[serde(default, rename = "type")]
    pub entity_type: Option<String>,
    /// The relation in the extractor's own words ("went hiking with").
    #[serde(default)]
    pub label: Option<String>,
}

/// What the fact extractor is asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractionOptions {
    /// Ask for the questions each fact answers (`[stm] fact_questions`).
    pub questions: bool,
}

impl Default for ExtractionOptions {
    fn default() -> Self {
        Self { questions: true }
    }
}

/// Prefix of every "no chat model" error and of the `learning_error` that
/// `push_dialogue` reports without one, so callers and tests can recognise it.
pub const LLM_NOT_CONFIGURED: &str = "LLM not configured";

/// Text → vector: the embedding model every store needs.
///
/// `Send + Sync` so `Arc<dyn Embedder>` can be shared and wrapped; every
/// implementor (reqwest-based provider clients, the local ONNX model, test
/// stubs) is genuinely thread-safe.
#[async_trait::async_trait]
pub trait Embedder: Send + Sync {
    /// The embedding of `text`.
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>>;

    /// The output dimension. The default probes by embedding a short text;
    /// providers that know it statically (e.g. local models) override.
    async fn embedding_dim(&self) -> Result<usize> {
        Ok(self.embed_text("dimension probe").await?.len())
    }

    /// Stable identifier of the model, `"<provider>:<model>"` (e.g.
    /// `"local:bge-small-en-v1.5"`). Recorded in store metadata; a change means
    /// the stores must be re-embedded. Default: `"unknown"`.
    fn embedding_model_id(&self) -> String {
        "unknown".to_string()
    }
}

/// The chat model: fact extraction, layer descriptions, compression and
/// summaries. It is optional — services that can use one take
/// `Option<Arc<dyn ChatModel>>`, and `None` is the no-chat mode (memory is
/// still stored and searched; nothing is extracted or summarized).
#[async_trait::async_trait]
pub trait ChatModel: Send + Sync {
    /// Extract factual statements from raw dialogue.
    async fn extract_facts(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
    ) -> Result<Vec<ExtractedFact>>;

    /// [`Self::extract_facts`] with `options`. The default ignores them;
    /// the model clients honour them.
    async fn extract_facts_with(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
        options: &ExtractionOptions,
    ) -> Result<Vec<ExtractedFact>> {
        let _ = options;
        self.extract_facts(dialogue, valid_ccls).await
    }

    /// A short description for a new cognitive context layer.
    async fn generate_ccl_description(&self, ccl_name: &str, context: &str) -> Result<String>;

    /// Compress/summarize text (old dialogue, a document) into a dense summary.
    async fn compress_context(&self, messages: &str) -> Result<String>;

    /// The questions each numbered fact of `input` answers (see
    /// `domain::extraction::questions_input`): one list per fact, in order.
    /// Used by `neurolithe enrich` for facts stored before extraction wrote
    /// questions; new facts get theirs from [`Self::extract_facts`].
    async fn fact_questions(&self, input: &str) -> Result<Vec<Vec<String>>> {
        let _ = input;
        anyhow::bail!("this chat model cannot write fact questions")
    }

    /// The people, organizations, places and things a document is about,
    /// from `input` (see `domain::subjects::subjects_input`). Used when a
    /// document is ingested and by `neurolithe link-subjects`, never on
    /// search.
    async fn document_subjects(
        &self,
        input: &str,
    ) -> Result<Vec<crate::domain::subjects::SubjectDraft>> {
        let _ = input;
        anyhow::bail!("this chat model cannot name document subjects")
    }

    /// Name a group of similar documents as a new concept for the long-term
    /// tree: `input` lists the existing branches and the group's documents
    /// (see `application::tree_growth::naming_input`). Used by tree growth
    /// only, never on search.
    async fn describe_concept(&self, input: &str) -> Result<crate::domain::growth::ConceptDraft> {
        let _ = input;
        anyhow::bail!("this chat model cannot name concepts")
    }
}

/// The models a process runs with: always an embedder, optionally a chat
/// model. Composition roots build one and hand each service the part it uses.
#[derive(Clone)]
pub struct Models {
    pub embedder: Arc<dyn Embedder>,
    pub chat: Option<Arc<dyn ChatModel>>,
}

impl Models {
    pub fn new(embedder: Arc<dyn Embedder>, chat: Option<Arc<dyn ChatModel>>) -> Self {
        Self { embedder, chat }
    }

    /// Embedder only: the no-chat mode.
    pub fn embed_only(embedder: Arc<dyn Embedder>) -> Self {
        Self::new(embedder, None)
    }
}

/// The [`EmbeddingIdentity`] of `embedder`: provider and model from
/// [`Embedder::embedding_model_id`] (`"provider:model"`; without a `:` the
/// provider is `"unknown"`), dimension from [`Embedder::embedding_dim`].
pub async fn embedding_identity(embedder: &dyn Embedder) -> Result<EmbeddingIdentity> {
    let id = embedder.embedding_model_id();
    let provider = match id.split_once(':') {
        Some((provider, _)) if !provider.is_empty() => provider.to_string(),
        _ => "unknown".to_string(),
    };
    Ok(EmbeddingIdentity {
        provider,
        model: id,
        dim: embedder.embedding_dim().await?,
    })
}
