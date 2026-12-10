//! Query service — the read use-case behind the `memory.query` bus door.
//!
//! Dispatches a parsed request by [`QueryScope`] to the existing retrieval
//! primitives ([`RetrievalService`] for STM, [`LtmRetrieval`] for LTM) and
//! returns application-layer results ([`QueryOutcome`]). The delivery layer
//! ([`crate::interfaces::bus_query`]) maps that outcome onto the wire envelope,
//! so this module has zero knowledge of Kafka or JSON shapes.
//!
//! The headline `ltm_via_stm` scope (design §5) is server-side compounding:
//! recall STM facts, fold them into a single seed embedding, and use that to
//! recall LTM — one round trip, reusing the recalled meaning.

use crate::application::ltm_retrieval::{LtmRetrieval, RecallResult};
use crate::application::retrieval::RetrievalService;
use crate::domain::models::{
    MemoryResult, REALITY_CCL, RecallOptions, SOURCE_DOCUMENT, TenantId, TimeFilter, WORKING_CCL,
};
use crate::domain::ports::Embedder;
use crate::domain::tuning::Ranking;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// How many top STM facts seed the LTM search in `ltm_via_stm`.
const SEED_FACT_COUNT: usize = 3;

/// CCL applied when a request omits one. The STM store's hybrid query filters
/// with `n.ccl IN (…)`, so an *empty* list matches **nothing** — it cannot mean
/// "all layers". We therefore default to the base `reality` layer, matching both
/// the MCP `query_memory` default and the agent-writes-default-`reality`
/// convention (design §7 / plan finding). Callers wanting another layer pass it
/// explicitly.
const DEFAULT_CCL: &str = REALITY_CCL;

/// What kind of read a `memory.query` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryScope {
    /// Recent, decaying facts only.
    Stm,
    /// Permanent knowledge tree only.
    Ltm,
    /// Both stores, independently.
    Both,
    /// STM recall seeds the LTM search (the headline, design §5).
    LtmViaStm,
    /// Working-memory map: recency-first situational notes for a `context_key`,
    /// with optional semantic enrichment (STM-WORKING-MEMORY §5). No `query`
    /// text required — recency is the backbone.
    StmMap,
}

/// A parsed, defaulted read request (application-layer — no wire types).
#[derive(Debug, Clone)]
pub struct QueryRequest {
    pub scope: QueryScope,
    pub tenant: String,
    pub query: String,
    pub k: usize,
    pub time_filter: TimeFilter,
    pub ccl: Vec<String>,
    /// Working-memory thread to orient by (`stm_map` only). `None` on ordinary
    /// reads.
    pub context_key: Option<String>,
    /// Original dialogue turns to add after the facts (STM scope). `None` =
    /// `[retrieval] dialogue_k`; `Some(0)` = none.
    pub dialogue_k: Option<usize>,
    /// Long-term-memory documents to add after the facts and dialogue (STM
    /// scope only; `None` or 0 = none).
    pub ltm_k: Option<usize>,
    /// Drop hits farther than this vector distance from the query. `None` =
    /// `[retrieval] max_distance` (unset = no cutoff).
    pub max_distance: Option<f64>,
    /// Run the graph leg: `None` = `[retrieval] graph_weight > 0`.
    pub graph: Option<bool>,
}

impl QueryRequest {
    /// A request with no extras: no dialogue or document hits beyond the
    /// configured defaults, no cutoff beyond the configured one.
    pub fn new(scope: QueryScope, tenant: String, query: String, k: usize) -> Self {
        Self {
            scope,
            tenant,
            query,
            k,
            time_filter: TimeFilter::default(),
            ccl: Vec::new(),
            context_key: None,
            dialogue_k: None,
            ltm_k: None,
            max_distance: None,
            graph: None,
        }
    }
}

/// The labelled result of a read, before wire mapping.
#[derive(Debug, Default)]
pub struct QueryOutcome {
    pub stm: Vec<MemoryResult>,
    pub ltm: Vec<RecallResult>,
    /// STM fact texts that seeded the LTM search (`ltm_via_stm` only).
    pub seeded_by: Vec<String>,
}

/// Reads STM + LTM for the bus query door.
pub struct QueryService {
    retrieval: RetrievalService,
    ltm: LtmRetrieval,
    embedder: Arc<dyn Embedder>,
    /// `[retrieval]` defaults for `dialogue_k` and `max_distance`.
    ranking: Ranking,
}

impl QueryService {
    pub fn new(
        retrieval: RetrievalService,
        ltm: LtmRetrieval,
        embedder: Arc<dyn Embedder>,
    ) -> Self {
        Self {
            retrieval,
            ltm,
            embedder,
            ranking: Ranking::default(),
        }
    }

    /// Use `ranking`'s defaults (`dialogue_k`, `max_distance`).
    pub fn with_ranking(mut self, ranking: Ranking) -> Self {
        self.ranking = ranking;
        self
    }

    /// Dispatch a request to the right store(s). Always returns a populated or
    /// empty outcome; the caller turns an `Err` into an error reply.
    pub async fn execute(&self, req: &QueryRequest) -> Result<QueryOutcome> {
        match req.scope {
            QueryScope::Stm => {
                let mut stm = self.stm_search(req).await?;
                let ltm_k = req.ltm_k.unwrap_or(0);
                if ltm_k > 0 {
                    // Documents only (concept hits are not answers): look a
                    // little deeper, then keep the first `ltm_k` documents.
                    let depth = (ltm_k * 3).min(crate::application::ltm_retrieval::RECALL_MAX_K);
                    let docs = self.ltm_recall(&req.query, depth).await?;
                    let max = self.max_distance(req);
                    stm.extend(
                        docs.iter()
                            .filter(|d| d.entry.kind == crate::domain::ltm::TreeNodeKind::Leaf)
                            .filter(|d| max.is_none_or(|m| d.distance <= m))
                            .take(ltm_k)
                            .map(document_hit),
                    );
                }
                Ok(QueryOutcome {
                    stm,
                    ..Default::default()
                })
            }
            QueryScope::Ltm => {
                let ltm = self.ltm_recall(&req.query, req.k).await?;
                Ok(QueryOutcome {
                    ltm,
                    ..Default::default()
                })
            }
            QueryScope::Both => {
                let stm = self.stm_search(req).await?;
                let ltm = self.ltm_recall(&req.query, req.k).await?;
                Ok(QueryOutcome {
                    stm,
                    ltm,
                    ..Default::default()
                })
            }
            QueryScope::LtmViaStm => self.ltm_via_stm(req).await,
            QueryScope::StmMap => {
                let stm = self.stm_map(req).await?;
                Ok(QueryOutcome {
                    stm,
                    ..Default::default()
                })
            }
        }
    }

    /// Working-memory map (STM-WORKING-MEMORY §5):
    /// **Pure context-scoped recency** — the only thing that reliably resolves
    /// an information-poor follow-up ("what is *its* id?"). It returns the most
    /// recent working notes *in this exact thread* and nothing else.
    ///
    /// It deliberately does **no** vector/semantic search. An earlier design
    /// enriched the map with a similarity search, but live use showed that fuzzy
    /// "find something similar" is wrong for a situational map: it dragged in
    /// unrelated documents (reality) and other threads' notes, so the agent
    /// answered about the wrong thing. Durable/semantic recall stays where it
    /// belongs — behind the explicit `memory.query` tool the agent invokes with
    /// its own precise query. With no `context_key` there is no thread to orient
    /// by, so the map is empty.
    async fn stm_map(&self, req: &QueryRequest) -> Result<Vec<MemoryResult>> {
        let Some(context_key) = req.context_key.as_deref() else {
            return Ok(Vec::new());
        };
        let tenant = TenantId(req.tenant.clone());
        // `stm_map` defaults to the working layer; an explicit ccl overrides.
        let ccl_filter: Vec<String> = if req.ccl.is_empty() {
            vec![WORKING_CCL.to_string()]
        } else {
            req.ccl.clone()
        };
        self.retrieval
            .recent_in_context(&tenant, &ccl_filter, context_key, req.k)
    }

    /// The request's relevance cutoff, else the configured one.
    fn max_distance(&self, req: &QueryRequest) -> Option<f64> {
        req.max_distance.or(self.ranking.max_distance)
    }

    /// STM hybrid search for the requested breadth `k`, followed by up to
    /// `dialogue_k` original dialogue turns. An empty CCL list falls back to
    /// [`DEFAULT_CCL`] (the store cannot express match-all).
    async fn stm_search(&self, req: &QueryRequest) -> Result<Vec<MemoryResult>> {
        let tenant = TenantId(req.tenant.clone());
        let ccl_filter: Vec<String> = if req.ccl.is_empty() {
            vec![DEFAULT_CCL.to_string()]
        } else {
            req.ccl.clone()
        };
        let max_distance = self.max_distance(req);
        let opts = RecallOptions {
            max_distance,
            with_distance: max_distance.is_some(),
            graph: req.graph,
            graph_seed_hits: None,
            category: if self.ranking.category_weight > 0.0 {
                self.retrieval.category(&req.query).await
            } else {
                None
            },
            ..Default::default()
        };
        let embedding = self.retrieval.embed(&req.query).await?;
        let mut hits = self.retrieval.facts(
            &tenant,
            &req.query,
            &embedding,
            &req.time_filter,
            &ccl_filter,
            req.k,
            &opts,
        )?;
        let dialogue_k = req.dialogue_k.unwrap_or(self.ranking.dialogue_k);
        if dialogue_k > 0 {
            hits.extend(self.retrieval.dialogue(
                &tenant,
                &req.query,
                &embedding,
                &req.time_filter,
                &ccl_filter,
                dialogue_k,
                &opts,
            )?);
        }
        Ok(hits)
    }

    /// Embed `text` and recall the `k` nearest LTM nodes within the recall
    /// distance cap (possibly none).
    async fn ltm_recall(&self, text: &str, k: usize) -> Result<Vec<RecallResult>> {
        let embedding = self.embedder.embed_text(text).await?;
        self.ltm.recall(text, &embedding, k)
    }

    /// The compound path: STM recall → seed(query ⊕ top-k fact texts) → one
    /// embed → LTM recall. Degrades to plain LTM recall when STM is empty.
    async fn ltm_via_stm(&self, req: &QueryRequest) -> Result<QueryOutcome> {
        let stm = self.stm_search(req).await?;

        let seed_facts: Vec<String> = stm
            .iter()
            .take(SEED_FACT_COUNT)
            .map(|m| m.fact.clone())
            .collect();

        // Seed reuses the recalled meaning; with no facts it's just the query,
        // so the compound degrades to a plain LTM recall (seededBy stays empty).
        let seed = if seed_facts.is_empty() {
            req.query.clone()
        } else {
            format!("{}\n{}", req.query, seed_facts.join("\n"))
        };

        let embedding = self.embedder.embed_text(&seed).await?;
        // The keyword leg uses the query's own words, not the seed facts.
        let ltm = self.ltm.recall(&req.query, &embedding, req.k)?;

        Ok(QueryOutcome {
            stm,
            ltm,
            seeded_by: seed_facts,
        })
    }
}

/// A long-term-memory hit as a `query_memory` item: its title and the
/// passage that matched (else its summary), with its document reference.
fn document_hit(hit: &RecallResult) -> MemoryResult {
    let text = hit.passage.as_deref().unwrap_or(&hit.entry.summary);
    let fact = if hit.entry.name.trim().is_empty() {
        text.to_string()
    } else {
        format!("{}: {}", hit.entry.name, text)
    };
    let leaf = hit.leaves.first();
    let mut item = MemoryResult::bare(
        fact,
        REALITY_CCL.to_string(),
        leaf.and_then(|l| l.provenance.ingested_at.clone())
            .unwrap_or_default(),
    );
    item.data_id = leaf.map(|l| l.data_id.clone());
    item.score = hit.score;
    item.distance = Some(hit.distance);
    item.source = Some(SOURCE_DOCUMENT.to_string());
    item
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::ltm::LtmRepository;
    use crate::domain::models::MemoryNode;
    use crate::domain::ports::MemoryRepository;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::ltm_repository::SqliteLtmRepository;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::{init_ltm_schema, init_schema};

    const DIM: usize = 4;

    struct FixedEmbedder;

    #[async_trait::async_trait]
    impl Embedder for FixedEmbedder {
        async fn embed_text(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }
    }

    fn service_with_facts(n: usize) -> QueryService {
        let stm_conn = init_db(None as Option<&String>).unwrap();
        init_schema(&stm_conn, DIM).unwrap();
        let stm = Arc::new(SqliteMemoryRepository::new(stm_conn));
        for i in 0..n {
            stm.store_node(
                &MemoryNode {
                    id: None,
                    tenant_id: TenantId("default".into()),
                    source_episode_id: None,
                    payload: serde_json::json!({ "fact": format!("fact {i}") }),
                    status: "active".into(),
                    ccl: REALITY_CCL.into(),
                    is_explicit: true,
                    support_count: 1,
                    relevance_score: 1.0,
                    context_key: None,
                },
                &[1.0, i as f32 * 0.01, 0.0, 0.0],
            )
            .unwrap();
        }
        let ltm_conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&ltm_conn, DIM).unwrap();
        let ltm: Arc<dyn LtmRepository> = Arc::new(SqliteLtmRepository::new(ltm_conn));
        let embedder: Arc<dyn Embedder> = Arc::new(FixedEmbedder);
        QueryService::new(
            RetrievalService::new(embedder.clone(), stm as Arc<dyn MemoryRepository>),
            LtmRetrieval::new(ltm),
            embedder,
        )
    }

    fn stm_request(k: usize) -> QueryRequest {
        QueryRequest::new(QueryScope::Stm, "default".into(), "fact".into(), k)
    }

    /// STM recall honours `k` above 10 (it used to be capped at 10 inside the
    /// retrieval service, whatever the caller asked for), and below it.
    #[tokio::test]
    async fn stm_search_honours_k() {
        let svc = service_with_facts(30);
        let many = svc.execute(&stm_request(25)).await.unwrap();
        assert_eq!(many.stm.len(), 25);
        let few = svc.execute(&stm_request(3)).await.unwrap();
        assert_eq!(few.stm.len(), 3);
    }
}
