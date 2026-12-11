//! Hydration: bring a long-term branch's documents back into short-term
//! memory, so fast recall (`query_memory`) covers the topic in use.
//!
//! Document facts in STM decay like any other fact: after a few idle weeks
//! they are archived and their vectors dropped, and STM search no longer
//! finds them. The documents stay in the LTM tree for good. Hydrating a
//! branch takes its newest documents and, for each:
//!
//! - revives an archived fact (active again, its vector copied back from the
//!   LTM leaf),
//! - reinforces an active one (as a read does), or
//! - makes a fact from the leaf's summary when the document has none (e.g.
//!   one filed by `remember_document`, which writes LTM only).
//!
//! No model is called: the leaf already holds the document's embedding, the
//! same vector the feeder wrote to both stores. Hydrated facts then decay
//! normally, so STM stays small and drops a topic that is no longer used.

use crate::domain::ltm::{LtmRepository, TreeNodeKind};
use crate::domain::models::{MemoryNode, REALITY_CCL, TenantId};
use crate::domain::ports::{Hydrated, MemoryRepository};
use anyhow::{Result, anyhow, bail};
use serde::Serialize;
use serde_json::json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// Documents a branch hydration pulls when the caller gives no limit.
pub const DEFAULT_HYDRATE_LIMIT: usize = 25;
/// The most documents one hydration may pull.
pub const MAX_HYDRATE_LIMIT: usize = 200;
/// Tree nodes a branch walk visits at most (a guard, far above real trees).
const MAX_BRANCH_NODES: usize = 20_000;

/// Which branch to hydrate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BranchRef {
    /// A `/`-separated concept path below the root (`shopping/online-orders`).
    /// Empty or `root` means the whole tree.
    Path(String),
    /// A tree node id (as `inspect` and `recall_ltm` report them).
    Id(i64),
}

/// What a hydration did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct HydrationReport {
    /// The branch hydrated (its path, `root`, or a node's name); empty for
    /// document hits.
    pub branch: String,
    /// Its tree node id; absent for document hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<i64>,
    /// Documents under the branch (all depths), before the limit.
    pub documents: usize,
    /// Facts that were active and were reinforced.
    pub refreshed: usize,
    /// Archived facts made active again.
    pub revived: usize,
    /// Facts made from a leaf summary (the document had none).
    pub created: usize,
    /// Documents left out: no stored vector, or nothing to write.
    pub skipped: usize,
}

impl HydrationReport {
    fn count(&mut self, outcome: Hydrated) {
        match outcome {
            Hydrated::Refreshed => self.refreshed += 1,
            Hydrated::Revived => self.revived += 1,
            Hydrated::Created => self.created += 1,
        }
    }

    /// Documents now active in STM because of this hydration.
    pub fn hydrated(&self) -> usize {
        self.refreshed + self.revived + self.created
    }
}

/// One document to hydrate: its leaf node, `dataId` and summary.
#[derive(Debug, Clone, PartialEq)]
struct LeafDoc {
    leaf_id: i64,
    data_id: String,
    summary: String,
}

/// Copies LTM documents into STM (see the module docs).
pub struct HydrationService {
    stm: Arc<dyn MemoryRepository>,
    ltm: Arc<dyn LtmRepository>,
    tenant: TenantId,
}

impl HydrationService {
    pub fn new(
        stm: Arc<dyn MemoryRepository>,
        ltm: Arc<dyn LtmRepository>,
        tenant: impl Into<String>,
    ) -> Self {
        Self {
            stm,
            ltm,
            tenant: TenantId(tenant.into()),
        }
    }

    /// Hydrate the newest `limit` documents under `branch` (all depths).
    /// Newest is the most recently filed (the highest leaf id; an updated
    /// document is filed anew).
    pub fn hydrate_branch(&self, branch: &BranchRef, limit: usize) -> Result<HydrationReport> {
        if limit == 0 || limit > MAX_HYDRATE_LIMIT {
            bail!("'limit' must be between 1 and {MAX_HYDRATE_LIMIT}");
        }
        let (node_id, name) = self.resolve(branch)?;
        let docs = self.documents_under(node_id)?;
        let mut report = HydrationReport {
            branch: name,
            node_id: Some(node_id),
            documents: docs.len(),
            ..Default::default()
        };
        self.hydrate(&docs[..docs.len().min(limit)], &mut report)?;
        Ok(report)
    }

    /// Hydrate the given document leaves (e.g. `recall_ltm`'s document hits).
    /// Ids that are not document leaves are ignored.
    pub fn hydrate_leaves(&self, leaf_ids: &[i64]) -> Result<HydrationReport> {
        let mut docs = Vec::new();
        let mut seen = HashSet::new();
        for &id in leaf_ids {
            let Some(node) = self.ltm.get_node(id)? else {
                continue;
            };
            if node.kind != TreeNodeKind::Leaf {
                continue;
            }
            let Some(leaf) = self.ltm.get_leaf(id)? else {
                continue;
            };
            if seen.insert(leaf.data_id.clone()) {
                docs.push(LeafDoc {
                    leaf_id: id,
                    data_id: leaf.data_id,
                    summary: leaf_text(&node.summary, &node.name),
                });
            }
        }
        let mut report = HydrationReport {
            documents: docs.len(),
            ..Default::default()
        };
        self.hydrate(&docs, &mut report)?;
        Ok(report)
    }

    fn hydrate(&self, docs: &[LeafDoc], report: &mut HydrationReport) -> Result<()> {
        let ids: Vec<i64> = docs.iter().map(|d| d.leaf_id).collect();
        let vectors = self.ltm.leaf_embeddings(&ids)?;
        for doc in docs {
            let Some(embedding) = vectors.get(&doc.leaf_id) else {
                report.skipped += 1;
                continue;
            };
            if doc.summary.is_empty() {
                report.skipped += 1;
                continue;
            }
            let outcome =
                self.stm
                    .hydrate_document(&doc.data_id, &self.fallback(doc), embedding)?;
            report.count(outcome);
        }
        Ok(())
    }

    /// The fact stored for a document that has none: the leaf summary,
    /// shaped like a feeder document fact (so forget-by-dataId and later
    /// re-ingests treat it as the document's fact).
    fn fallback(&self, doc: &LeafDoc) -> MemoryNode {
        MemoryNode {
            id: None,
            tenant_id: self.tenant.clone(),
            source_episode_id: None,
            payload: json!({
                "fact": doc.summary,
                "tags": [],
                "dataId": doc.data_id,
            }),
            status: "active".into(),
            ccl: REALITY_CCL.into(),
            is_explicit: true,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        }
    }

    /// The node a branch reference names, with a display name.
    fn resolve(&self, branch: &BranchRef) -> Result<(i64, String)> {
        match branch {
            BranchRef::Id(id) => {
                let node = self
                    .ltm
                    .get_node(*id)?
                    .ok_or_else(|| anyhow!("no tree node with id {id}"))?;
                Ok((*id, node.name))
            }
            BranchRef::Path(path) => {
                let segments: Vec<&str> = path
                    .split('/')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                let segments = match segments.as_slice() {
                    ["root", rest @ ..] => rest.to_vec(),
                    _ => segments,
                };
                let id = self
                    .ltm
                    .spine_node(&segments)?
                    .ok_or_else(|| anyhow!("no branch '{path}' in the tree"))?;
                let name = if segments.is_empty() {
                    "root".to_string()
                } else {
                    segments.join("/")
                };
                Ok((id, name))
            }
        }
    }

    /// Every document under `node_id` (the node itself if it is a leaf),
    /// newest first, one per `dataId`.
    fn documents_under(&self, node_id: i64) -> Result<Vec<LeafDoc>> {
        let mut docs: HashMap<i64, LeafDoc> = HashMap::new();
        if let Some(node) = self.ltm.get_node(node_id)?
            && node.kind == TreeNodeKind::Leaf
        {
            if let Some(leaf) = self.ltm.get_leaf(node_id)? {
                docs.insert(
                    node_id,
                    LeafDoc {
                        leaf_id: node_id,
                        data_id: leaf.data_id,
                        summary: leaf_text(&node.summary, &node.name),
                    },
                );
            }
            return Ok(docs.into_values().collect());
        }

        let mut queue = VecDeque::from([node_id]);
        let mut visited = HashSet::from([node_id]);
        while let Some(parent) = queue.pop_front() {
            let leaves: HashMap<i64, String> = self
                .ltm
                .get_child_leaves(parent)?
                .into_iter()
                .map(|l| (l.tree_node_id, l.data_id))
                .collect();
            for child in self.ltm.get_children(parent)? {
                let Some(id) = child.id else { continue };
                if child.kind == TreeNodeKind::Leaf {
                    if let Some(data_id) = leaves.get(&id) {
                        docs.entry(id).or_insert_with(|| LeafDoc {
                            leaf_id: id,
                            data_id: data_id.clone(),
                            summary: leaf_text(&child.summary, &child.name),
                        });
                    }
                } else if visited.insert(id) {
                    if visited.len() > MAX_BRANCH_NODES {
                        bail!("branch has more than {MAX_BRANCH_NODES} nodes");
                    }
                    queue.push_back(id);
                }
            }
        }

        let mut docs: Vec<LeafDoc> = docs.into_values().collect();
        docs.sort_by(|a, b| b.leaf_id.cmp(&a.leaf_id));
        let mut seen = HashSet::new();
        docs.retain(|d| seen.insert(d.data_id.clone()));
        Ok(docs)
    }
}

/// A leaf's text for a new fact: its summary, else its title.
fn leaf_text(summary: &str, name: &str) -> String {
    let summary = summary.trim();
    if summary.is_empty() {
        name.trim().to_string()
    } else {
        summary.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::ltm::{Provenance, SpineSeed, TreeNode};
    use crate::domain::models::TimeFilter;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::ltm_repository::SqliteLtmRepository;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::{init_ltm_schema, init_schema};

    const DIM: usize = 4;
    const TENANT: &str = "default";

    struct World {
        stm: Arc<SqliteMemoryRepository>,
        ltm: Arc<SqliteLtmRepository>,
        svc: HydrationService,
    }

    /// A tree with `garden`, `garden/tools` and `travel`.
    fn world() -> World {
        let stm_conn = init_db(None as Option<&String>).unwrap();
        init_schema(&stm_conn, DIM).unwrap();
        let stm = Arc::new(SqliteMemoryRepository::new(stm_conn));
        let ltm_conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&ltm_conn, DIM).unwrap();
        let ltm = Arc::new(SqliteLtmRepository::new(ltm_conn));
        ltm.seed_spine_from(&[
            SpineSeed::new("garden", "Plants and garden work."),
            SpineSeed::new("garden/tools", "Garden tools."),
            SpineSeed::new("travel", "Trips."),
        ])
        .unwrap();
        let svc = HydrationService::new(
            stm.clone() as Arc<dyn MemoryRepository>,
            ltm.clone() as Arc<dyn LtmRepository>,
            TENANT,
        );
        World { stm, ltm, svc }
    }

    fn vector(i: usize) -> Vec<f32> {
        let mut v = vec![0.1; DIM];
        v[i % DIM] = 1.0;
        v
    }

    impl World {
        fn branch(&self, path: &[&str]) -> i64 {
            self.ltm.spine_node(path).unwrap().unwrap()
        }

        /// File a document leaf under `path` with embedding `vector(i)`.
        fn file(&self, path: &[&str], data_id: &str, summary: &str, i: usize) -> i64 {
            self.ltm
                .create_leaf_node(
                    &TreeNode::new(data_id, summary, TreeNodeKind::Leaf),
                    &vector(i),
                    data_id,
                    &Provenance {
                        source: "test".into(),
                        ingested_at: None,
                        confidence: 1.0,
                    },
                    self.branch(path),
                    None,
                )
                .unwrap()
        }

        /// The document's STM fact, as the feeder writes it.
        fn fact(&self, data_id: &str, status: &str, i: usize) {
            let node = MemoryNode {
                status: status.into(),
                relevance_score: if status == "active" { 0.5 } else { 0.05 },
                ..self.svc.fallback(&LeafDoc {
                    leaf_id: 0,
                    data_id: data_id.into(),
                    summary: format!("fact about {data_id}"),
                })
            };
            self.stm
                .replace_document_node(data_id, &node, &vector(i))
                .unwrap();
        }

        fn statuses(&self, data_id: &str) -> Vec<String> {
            self.stm
                .find_document_nodes(data_id)
                .unwrap()
                .into_iter()
                .map(|n| n.status)
                .collect()
        }

        /// Whether a vector search near `vector(i)` returns `data_id`.
        fn searchable(&self, data_id: &str, i: usize) -> bool {
            self.stm
                .query_with_graph(
                    "",
                    &vector(i),
                    &TenantId(TENANT.into()),
                    &TimeFilter::default(),
                    &[REALITY_CCL.to_string()],
                    10,
                )
                .unwrap()
                .iter()
                .any(|r| r.data_id.as_deref() == Some(data_id))
        }
    }

    #[test]
    fn an_archived_document_fact_is_revived_and_searchable_again() {
        let w = world();
        w.file(&["garden", "tools"], "doc-spade", "Receipt for a spade", 0);
        w.fact("doc-spade", "archived", 0);
        assert!(
            !w.searchable("doc-spade", 0),
            "archived facts have no vector"
        );

        let report = w
            .svc
            .hydrate_branch(&BranchRef::Path("garden".into()), 10)
            .unwrap();

        assert_eq!(report.revived, 1);
        assert_eq!(report.documents, 1);
        assert_eq!(w.statuses("doc-spade"), ["active"]);
        assert!(w.searchable("doc-spade", 0));
        let fact = &w.stm.find_document_nodes("doc-spade").unwrap()[0];
        assert_eq!(fact.relevance_score, 1.0);
        assert_eq!(fact.payload["fact"], "fact about doc-spade", "text kept");
    }

    #[test]
    fn active_facts_are_reinforced_and_missing_ones_made_from_the_leaf() {
        let w = world();
        w.file(&["garden"], "doc-seeds", "Seed order for tomatoes", 1);
        w.file(&["garden"], "doc-note", "Note on pruning roses", 2);
        w.fact("doc-seeds", "active", 1);

        let report = w
            .svc
            .hydrate_branch(&BranchRef::Path("garden".into()), 10)
            .unwrap();

        assert_eq!((report.refreshed, report.created), (1, 1));
        let seeds = &w.stm.find_document_nodes("doc-seeds").unwrap();
        assert_eq!(seeds.len(), 1, "no duplicate fact");
        assert_eq!(seeds[0].relevance_score, 1.0);
        let note = &w.stm.find_document_nodes("doc-note").unwrap();
        assert_eq!(note.len(), 1);
        assert_eq!(note[0].payload["fact"], "Note on pruning roses");
        assert_eq!(note[0].payload["dataId"], "doc-note");
        assert!(w.searchable("doc-note", 2));

        // Hydrating again only reinforces.
        let again = w
            .svc
            .hydrate_branch(&BranchRef::Path("garden".into()), 10)
            .unwrap();
        assert_eq!((again.refreshed, again.created, again.revived), (2, 0, 0));
        assert_eq!(w.stm.find_document_nodes("doc-note").unwrap().len(), 1);
    }

    #[test]
    fn only_the_branch_is_hydrated_newest_first_up_to_the_limit() {
        let w = world();
        w.file(&["garden"], "doc-old", "Old garden bill", 0);
        w.file(&["garden", "tools"], "doc-mid", "Rake receipt", 1);
        w.file(&["garden"], "doc-new", "New garden bill", 2);
        w.file(&["travel"], "doc-trip", "Train ticket", 3);

        let report = w
            .svc
            .hydrate_branch(&BranchRef::Path("root/garden".into()), 2)
            .unwrap();

        assert_eq!(report.branch, "garden");
        assert_eq!(report.documents, 3, "all depths count");
        assert_eq!(report.created, 2);
        assert_eq!(w.statuses("doc-new"), ["active"]);
        assert_eq!(w.statuses("doc-mid"), ["active"]);
        assert!(w.statuses("doc-old").is_empty(), "past the limit");
        assert!(w.statuses("doc-trip").is_empty(), "another branch");
    }

    #[test]
    fn a_branch_by_id_and_document_hits_hydrate_too() {
        let w = world();
        let trip = w.file(&["travel"], "doc-trip", "Train ticket", 3);
        let travel = w.branch(&["travel"]);

        let by_id = w.svc.hydrate_branch(&BranchRef::Id(travel), 5).unwrap();
        assert_eq!((by_id.branch.as_str(), by_id.created), ("travel", 1));

        // Hits: a leaf (twice) and a concept, which is ignored.
        let hits = w.svc.hydrate_leaves(&[trip, trip, travel]).unwrap();
        assert_eq!((hits.documents, hits.refreshed), (1, 1));
    }

    #[test]
    fn bad_branches_and_limits_are_refused() {
        let w = world();
        let path = |p: &str| BranchRef::Path(p.into());
        assert!(w.svc.hydrate_branch(&path("garden/nope"), 5).is_err());
        assert!(w.svc.hydrate_branch(&BranchRef::Id(9_999), 5).is_err());
        assert!(w.svc.hydrate_branch(&path("garden"), 0).is_err());
        assert!(
            w.svc
                .hydrate_branch(&path("garden"), MAX_HYDRATE_LIMIT + 1)
                .is_err()
        );
    }
}
