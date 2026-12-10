use serde::{Deserialize, Serialize};

/// The default cognitive layer for knowledge facts (documents, extracted facts).
pub const REALITY_CCL: &str = "reality";

/// The one tenant every row carries. Isolation is physical — each workspace is
/// its own pair of store files — so tenancy is no longer an API concept. The
/// `tenant_id` DB columns stay for now (Phase 3 removes them); schema migration
/// v2 rewrites any legacy value to this one.
pub const WORKSPACE_TENANT: &str = "default";

/// The working-memory layer: short-lived situational notes the agent leaves for
/// itself (STM-WORKING-MEMORY). Decays on a much shorter half-life than
/// `reality` so stale session context fades fast (see [`crate::domain::decay`]).
pub const WORKING_CCL: &str = "working";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TenantId(pub String);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionId(pub String);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CclDefinition {
    pub id: Option<i64>,
    pub tenant_id: TenantId,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    pub id: Option<i64>,
    pub tenant_id: TenantId,
    pub session_id: SessionId,
    pub raw_dialogue: String,
    pub ccl: String,
    pub created_at: Option<String>,
    /// When the turn was said, as the caller gave it (`YYYY-MM-DD[...]`).
    /// `None` when unknown; `created_at` is then the best guess. Fact
    /// extraction resolves relative dates ("last Saturday") against it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occurred_at: Option<String>,
}

/// Where a recall hit came from (`MemoryResult::source`). Facts carry no
/// source, so existing callers see the fact results they always did.
pub const SOURCE_DIALOGUE: &str = "dialogue";
/// A hit that is a long-term-memory document (see `query_memory`'s `ltm_k`).
pub const SOURCE_DOCUMENT: &str = "document";

/// Payload `kind` of an entity node: the target of an extracted relationship
/// (a person, place or thing named by a fact). Entities hold the graph
/// together but are not facts, so recall never returns them as hits; they
/// appear in their facts' `connections` instead.
pub const ENTITY_KIND: &str = "entity";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryNode {
    pub id: Option<i64>,
    pub tenant_id: TenantId,
    pub source_episode_id: Option<i64>,
    pub payload: serde_json::Value,

    // Cognitive Attributes
    pub status: String,
    pub ccl: String,
    pub is_explicit: bool,
    pub support_count: i32,
    pub relevance_score: f64,

    /// Working-memory context key (the *who/where* axis, orthogonal to `ccl`).
    /// Set only on situational notes so recency orientation can be scoped to one
    /// active thread/run-chain (STM-WORKING-MEMORY §5a). Knowledge-path writes
    /// (feeder, sleep pipeline, direct `store_memory`) leave it `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub source_id: i64,
    pub target_id: i64,
    pub relation: String,
    pub ccl: String,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub weight: f64,
}

/// Per-call recall options beyond the query itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecallOptions {
    /// Drop hits whose vector distance from the query is above this.
    pub max_distance: Option<f64>,
    /// Report each hit's vector distance.
    pub with_distance: bool,
    /// Run the graph leg (facts linked to what the query is about): `None`
    /// = `[retrieval] graph_weight > 0`, `Some(false)` = off for this call.
    pub graph: Option<bool>,
    /// Seed the graph leg also from this many top direct hits' entities:
    /// `None` = `[retrieval] graph_seed_hits`. (Not exposed on MCP; `eval`
    /// uses it to compare settings on one store.)
    pub graph_seed_hits: Option<usize>,
    /// How the k results are picked from the ranked candidates (see
    /// `domain::selection`): `None` = `[retrieval]` settings.
    pub selection: Option<crate::domain::selection::Selection>,
    /// The category word of the query and its embedding (see
    /// `domain::category`), set by the caller when the query has one: turns
    /// on the category leg. `None` = no category leg.
    pub category: Option<CategoryProbe>,
    /// Category-leg weight for this call: `None` = `[retrieval]
    /// category_weight`. (Not exposed on MCP; `eval` compares weights.)
    pub category_weight: Option<f64>,
}

/// A query's category word and its embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct CategoryProbe {
    pub word: String,
    pub embedding: Vec<f32>,
}

/// Temporal filter for memory queries
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TimeFilter {
    pub after: Option<String>,
    pub before: Option<String>,
}

/// Token-optimized output for query_memory. Deliberately hides internal
/// node ids/scores, but **does** carry the external `data_id` (the archive
/// reference), so a search hit can be handed straight to its source system to fetch
/// the original — the search → trace → fetch pipeline the agent needs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryResult {
    pub fact: String,
    pub ccl: String,
    pub last_updated: String,
    pub connections: Vec<MemoryConnection>,
    /// The document/archive reference this fact came from (`dataId` in the
    /// payload), when present. Lets the agent go straight from a `query_memory`
    /// hit to fetching the source without a second scan of the `stm` view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_id: Option<String>,
    /// Working-memory context key, populated only by the recency read
    /// (`recent_in_context`); `None` on ordinary knowledge retrieval. Lets the
    /// bus reply tell the agent which thread a situational note belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_key: Option<String>,
    /// The fused search score of a direct hit (higher is better), when
    /// `[retrieval] include_scores` is on. `None` for graph neighbours and
    /// recency reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Vector distance from the query (smaller is closer) of a direct hit,
    /// when the caller asked for a relevance cutoff (`max_distance`) or
    /// `[retrieval] include_scores` is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<f64>,
    /// `"dialogue"` for an original dialogue turn, `"document"` for a
    /// long-term-memory document; absent for an extracted fact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// When a dialogue hit was said (`push_dialogue`'s `timestamp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occurred_at: Option<String>,
}

impl MemoryResult {
    /// A result with only its text and layer set; the rest empty.
    pub fn bare(fact: String, ccl: String, last_updated: String) -> Self {
        Self {
            fact,
            ccl,
            last_updated,
            connections: Vec::new(),
            data_id: None,
            context_key: None,
            score: None,
            distance: None,
            source: None,
            occurred_at: None,
        }
    }
}

/// A 1-hop connection returned in query results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConnection {
    /// How they are linked: for a fact and an entity, one of
    /// `domain::graph::RELATIONS`.
    pub relation: String,
    /// The extractor's own wording of the relation, when it had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub entity: String,
    pub ccl: String,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_model_serialization() {
        let node = MemoryNode {
            id: Some(1),
            tenant_id: TenantId("tenant-123".into()),
            source_episode_id: Some(42),
            payload: json!({"fact": "User is a programmer", "tags": ["profession"]}),
            status: "active".into(),
            ccl: "reality".into(),
            is_explicit: true,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        };

        let serialized = serde_json::to_string(&node).unwrap();
        assert!(serialized.contains("tenant-123"));

        let deserialized: MemoryNode = serde_json::from_str(&serialized).unwrap();
        assert_eq!(node, deserialized);
    }
}
