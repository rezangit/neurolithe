//! Long-Term Memory (LTM) domain — the permanent knowledge tree.
//!
//! LTM is a poly-hierarchy (DAG) of concept nodes with documents attached as
//! leaves by `dataId` reference. It never decays. The actual content stays in
//! the source system; LTM holds *meaning* (rolling summaries + embeddings) and the
//! `dataId` pointer only.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// What a tree node represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TreeNodeKind {
    /// Curated backbone — the user's main branches, seeded once.
    Spine,
    /// AI-created concept node grown under the spine.
    Grown,
    /// Holding area for documents that found no good concept match.
    Inbox,
    /// A document, attached by `dataId` (see [`Leaf`]).
    Leaf,
}

impl TreeNodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TreeNodeKind::Spine => "spine",
            TreeNodeKind::Grown => "grown",
            TreeNodeKind::Inbox => "inbox",
            TreeNodeKind::Leaf => "leaf",
        }
    }

    pub fn from_db_str(s: &str) -> Result<Self> {
        Ok(match s {
            "spine" => TreeNodeKind::Spine,
            "grown" => TreeNodeKind::Grown,
            "inbox" => TreeNodeKind::Inbox,
            "leaf" => TreeNodeKind::Leaf,
            other => anyhow::bail!("unknown tree_node kind: {other}"),
        })
    }
}

/// A concept (or leaf) node in the knowledge tree.
///
/// Concept nodes carry a rolling `summary` (indexed in `fts_ltm`) and an
/// embedding of that summary (in `vec_ltm`). `permanent` is always true — the
/// decay path must never touch LTM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeNode {
    pub id: Option<i64>,
    pub name: String,
    pub summary: String,
    pub kind: TreeNodeKind,
    pub permanent: bool,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
}

impl TreeNode {
    /// A new permanent node with no DB-assigned id/timestamps yet.
    pub fn new(name: impl Into<String>, summary: impl Into<String>, kind: TreeNodeKind) -> Self {
        Self {
            id: None,
            name: name.into(),
            summary: summary.into(),
            kind,
            permanent: true,
            created_at: None,
            updated_at: None,
        }
    }
}

/// A directed parent → child edge. A child may have several parents (DAG), so
/// `(parent_id, child_id)` together identify the edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeEdge {
    pub parent_id: i64,
    pub child_id: i64,
    pub weight: f64,
}

impl TreeEdge {
    pub fn new(parent_id: i64, child_id: i64) -> Self {
        Self {
            parent_id,
            child_id,
            weight: 1.0,
        }
    }
}

/// Where a leaf came from: source, ingest time, and the placement confidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub source: String,
    pub ingested_at: Option<String>,
    pub confidence: f64,
}

/// A document's full text, kept for recall's keyword leg (one per `dataId`).
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentBody {
    pub title: String,
    pub text: String,
}

/// A document attached to a leaf tree node by `dataId` reference. The bytes
/// live in the source system; LTM stores only the pointer + provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Leaf {
    pub tree_node_id: i64,
    pub data_id: String,
    pub provenance: Provenance,
}

/// One curated spine branch to seed, from config `[ltm.spine]`. `path` is
/// `/`-separated and relative to the root (e.g. `"work/projects"`); missing
/// intermediate branches are created with an empty description. The inbox is
/// always created and need not be listed.
///
/// `examples` are kinds of document the branch holds ("lab test results",
/// "prescription from a pharmacy"). Placement matches a document against
/// the mean of the embeddings of `name: description` and of each example
/// (see [`SpineSeed::identity`]), which places documents far better than
/// the short label alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpineSeed {
    pub path: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub examples: Vec<String>,
}

impl SpineSeed {
    pub fn new(path: &str, description: &str) -> Self {
        Self {
            path: path.to_string(),
            description: description.to_string(),
            examples: Vec::new(),
        }
    }

    /// With these example kinds of document.
    pub fn with_examples(mut self, examples: &[&str]) -> Self {
        self.examples = examples.iter().map(|e| e.to_string()).collect();
        self
    }

    /// The branch's own name (the path's last segment).
    pub fn name(&self) -> &str {
        self.segments().last().copied().unwrap_or("")
    }

    /// The label text embedded for the branch: `name: description`, or the
    /// name alone (what 0.9 and earlier embedded).
    pub fn label_text(&self) -> String {
        concept_label(self.name(), &self.description)
    }

    /// Every text the branch's match vector is the mean of: the label, then
    /// each non-empty example.
    pub fn identity_texts(&self) -> Vec<String> {
        let mut texts = vec![self.label_text()];
        texts.extend(
            self.examples
                .iter()
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty()),
        );
        texts
    }

    /// The identity recorded beside the branch's vector: its texts, one per
    /// line. A change re-embeds the branch.
    pub fn identity(&self) -> String {
        self.identity_texts().join("\n")
    }

    /// The path's branch names, ignoring empty segments and surrounding space.
    pub fn segments(&self) -> Vec<&str> {
        self.path
            .split('/')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    }
}

/// The label text of a concept: `name: description`, or the name alone.
pub fn concept_label(name: &str, description: &str) -> String {
    if description.trim().is_empty() {
        name.to_string()
    } else {
        format!("{name}: {description}")
    }
}

/// The generic default spine: `root` → `inbox` (implicit), `notes`,
/// `documents`. Deliberately minimal — the tree grows from use, and users
/// shape it via `[ltm.spine]`.
pub fn default_spine() -> Vec<SpineSeed> {
    vec![
        SpineSeed::new("notes", "Notes, ideas, decisions, and facts worth keeping."),
        SpineSeed::new(
            "documents",
            "Documents, references, and longer texts filed for later recall.",
        ),
    ]
}

/// A concept node, its parent (if any) and its match vector.
pub type ConceptVector = (TreeNode, Option<i64>, Vec<f32>);

/// Persistence port for the LTM knowledge tree. Synchronous, like
/// [`crate::domain::ports::MemoryRepository`]; the SQLite impl serializes
/// access internally.
pub trait LtmRepository {
    /// Insert a tree node; if `embedding` is given it is stored in `vec_ltm`
    /// (must match the LTM vector dimension). Returns the new node id.
    fn create_node(&self, node: &TreeNode, embedding: Option<&[f32]>) -> Result<i64>;

    /// Add a parent → child edge (idempotent on the pair).
    fn add_edge(&self, edge: &TreeEdge) -> Result<()>;

    /// Attach a document leaf (`tree_node_id` → `data_id` + provenance).
    fn create_leaf(&self, leaf: &Leaf) -> Result<()>;

    /// File a document leaf in **one transaction**: the leaf tree node (its
    /// embedding in the leaf vector index), its `data_id` link and provenance,
    /// and the `parent_id` → leaf edge, plus (when given) the document's full
    /// `body`, upserted by `data_id`. A crash can't leave a half-filed,
    /// unlinked leaf behind, nor a newer text beside an older leaf (W3R-2).
    /// When `provenance.ingested_at` is `None` it is stamped with the node's
    /// `created_at`. Returns the new node id.
    fn create_leaf_node(
        &self,
        node: &TreeNode,
        embedding: &[f32],
        data_id: &str,
        provenance: &Provenance,
        parent_id: i64,
        body: Option<&DocumentBody>,
    ) -> Result<i64>;

    /// Fetch a node by id.
    fn get_node(&self, id: i64) -> Result<Option<TreeNode>>;

    /// Direct children of a node.
    fn get_children(&self, parent_id: i64) -> Result<Vec<TreeNode>>;

    /// Direct parents of a node (may be several — DAG).
    fn get_parents(&self, child_id: i64) -> Result<Vec<TreeNode>>;

    /// The leaf node carrying a given `data_id`, if any.
    fn get_node_by_data_id(&self, data_id: &str) -> Result<Option<TreeNode>>;

    /// **Every** leaf node carrying `data_id`, oldest first. Normally at most
    /// one; more only after an interrupted replace, which callers then heal.
    fn get_nodes_by_data_id(&self, data_id: &str) -> Result<Vec<TreeNode>>;

    /// Concept nodes (`spine`/`grown`) whose summary embedding is within
    /// `max_distance` of `embedding`, nearest first. Used by placement to find
    /// the best home for a new document. Leaves and the inbox are never match
    /// targets. Returns each match with its vector distance.
    fn find_similar_concepts(
        &self,
        embedding: &[f32],
        max_distance: f64,
        limit: usize,
    ) -> Result<Vec<(TreeNode, f64)>>;

    /// Nearest embedded nodes across concepts **and document leaves** (unlike
    /// [`find_similar_concepts`](Self::find_similar_concepts), which is
    /// concept-only for placement). Used by recall so a document is reachable by
    /// meaning even while it sits under the inbox (before the tree grows real
    /// concepts around it).
    fn find_similar_any(
        &self,
        embedding: &[f32],
        max_distance: f64,
        limit: usize,
    ) -> Result<Vec<(TreeNode, f64)>>;

    /// The document leaf attached to a given tree node, if that node is a leaf.
    fn get_leaf(&self, tree_node_id: i64) -> Result<Option<Leaf>>;

    /// The inbox holding node (the placement fallback), if seeded.
    fn get_inbox(&self) -> Result<Option<TreeNode>>;

    /// Replace a node's rolling summary (and bump `updated_at`).
    fn update_summary(&self, node_id: i64, summary: &str) -> Result<()>;

    /// Set (or replace) a concept node's placement embedding in `vec_ltm`.
    /// Concept vectors are the stable anchors placement matches against; they are
    /// derived from the concept's curated identity, **not** its rolling summary,
    /// so filing does not drift as documents accumulate.
    fn set_concept_embedding(&self, node_id: i64, embedding: &[f32]) -> Result<()>;

    /// Concept nodes (`spine`/`grown`) that have no `vec_ltm` embedding yet — the
    /// ones placement is blind to. The daemon embeds these at startup so the
    /// spine is a live set of match targets (fixes the "everything falls to the
    /// inbox" bug: an un-embedded spine can never match).
    fn concepts_missing_embedding(&self) -> Result<Vec<TreeNode>>;

    /// The concept at `path` (branch names from the root, as seeded), if any.
    fn spine_node(&self, path: &[&str]) -> Result<Option<i64>>;

    /// The identity a concept's vector was last embedded from (see
    /// [`SpineSeed::identity`]); `None` when unrecorded.
    fn concept_identity(&self, node_id: i64) -> Result<Option<String>>;

    /// Store a concept's match vector together with the identity it was
    /// embedded from, in one transaction.
    fn set_concept_vector(&self, node_id: i64, embedding: &[f32], identity: &str) -> Result<()>;

    /// Forget every recorded concept identity, so the next sync re-embeds
    /// each seeded concept (after re-embedding with another model).
    fn clear_concept_identities(&self) -> Result<()>;

    /// Every concept (`spine`/`grown`) with a match vector: `(node, first
    /// parent id or None for a root, vector)`. Read by tree growth.
    fn concept_vectors(&self) -> Result<Vec<ConceptVector>>;

    /// Create a grown concept named `name` under `parent`, with its match
    /// vector and the definition it was embedded from (the texts joined by
    /// newline), in one transaction. The definition is kept so the concept
    /// can be re-embedded later (another model); it is also recorded as the
    /// concept's identity. Returns the new node id.
    fn create_grown_concept(
        &self,
        parent: i64,
        name: &str,
        definition: &str,
        embedding: &[f32],
    ) -> Result<i64>;

    /// Every grown concept's definition: `(node id, definition)`.
    fn concept_definitions(&self) -> Result<Vec<(i64, String)>>;

    /// Tree growth's recorded chat replies, `(key, draft JSON)`: a dry run
    /// records them so the real run names the same groups the same way.
    fn growth_drafts(&self) -> Result<Vec<(String, String)>> {
        Ok(Vec::new())
    }

    /// Record tree growth's chat replies (see [`Self::growth_drafts`]).
    fn put_growth_drafts(&self, drafts: &[(String, String)]) -> Result<()> {
        let _ = drafts;
        Ok(())
    }

    /// Record a result report (see [`crate::domain::reports`]); returns its
    /// id. Reports are labels, not derived data: resets keep them.
    fn add_report(
        &self,
        tool: crate::domain::reports::ReportTool,
        problem: crate::domain::reports::ReportProblem,
        report: &crate::domain::reports::NewReport,
    ) -> Result<i64> {
        let _ = (tool, problem, report);
        anyhow::bail!("this store does not keep result reports")
    }

    /// Reports, newest first; `open_only` leaves out resolved ones.
    fn reports(
        &self,
        open_only: bool,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<crate::domain::reports::ResultReport>> {
        let _ = (open_only, limit, offset);
        Ok(Vec::new())
    }

    /// `(open, resolved)` report counts.
    fn report_counts(&self) -> Result<(usize, usize)> {
        Ok((0, 0))
    }

    /// Record the outcome of replaying report `id`.
    fn record_report_check(&self, id: i64, passed: bool) -> Result<()> {
        let _ = (id, passed);
        Ok(())
    }

    /// Mark report `id` resolved (`false` if there is no such report).
    fn resolve_report(&self, id: i64) -> Result<bool> {
        let _ = id;
        Ok(false)
    }

    /// Every document leaf with exactly one parent: `(leaf id, parent id,
    /// stored embedding)`, for re-filing. A leaf under several parents
    /// (filed by hand into more than one branch) is left out.
    fn single_parent_leaves(&self) -> Result<Vec<(i64, i64, Vec<f32>)>>;

    /// Up to `sample` document leaves with their **stored** embedding:
    /// `(leaf node id, leaf title, embedding)`. The `inspect` placement view
    /// re-runs placement on them (read-only, no LLM) to show the real distance
    /// scale and the runner-up concept, so the placement cutoff and margin can
    /// be tuned to actual data.
    fn sample_leaf_embeddings(&self, sample: usize) -> Result<Vec<(i64, String, Vec<f32>)>>;

    /// Delete a node and everything attached to it: its edges (either
    /// direction), its vector, and its leaf rows. Used by tombstone/forget.
    fn delete_node(&self, node_id: i64) -> Result<()>;

    /// Delete a node like [`Self::delete_node`] and, in the **same
    /// transaction**, set each `(node_id, summary)` in `summaries` (the
    /// node's parents' recomputed summaries). A crash can't leave a parent
    /// summary that still lists the deleted node.
    fn delete_node_with_summaries(&self, node_id: i64, summaries: &[(i64, String)]) -> Result<()>;

    /// Remove a single parent → child edge (no-op if absent). Used by the inbox
    /// gardener to re-home a leaf from the inbox to a concept.
    fn remove_edge(&self, parent_id: i64, child_id: i64) -> Result<()>;

    /// Document leaves currently under the inbox, each with its **stored**
    /// embedding — so the gardener can re-run placement on them without
    /// re-embedding (no LLM). Used to re-home the inbox after a threshold change
    /// or a new spine branch, avoiding a full replay.
    fn inbox_leaf_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>>;

    /// Ensure `root`, the inbox, and every branch in `seeds` exist, creating
    /// only the missing ones (additive & idempotent — existing branches keep
    /// their leaves and summaries). Re-run after a hard reset.
    fn seed_spine_from(&self, seeds: &[SpineSeed]) -> Result<()>;

    /// [`seed_spine_from`](Self::seed_spine_from) with [`default_spine`].
    fn seed_spine(&self) -> Result<()> {
        self.seed_spine_from(&default_spine())
    }

    /// Wipe the entire tree (nodes, edges, leaves, vectors), keeping the schema.
    /// Used by hard reset; the caller re-seeds the spine afterward.
    fn reset_store(&self) -> Result<()>;

    /// Top-level nodes — those with no parent edge. The map starts here.
    fn get_roots(&self) -> Result<Vec<TreeNode>>;

    /// The document leaves attached directly under a node (its leaf children),
    /// each with `data_id` + provenance. Used by drill/recall.
    fn get_child_leaves(&self, parent_id: i64) -> Result<Vec<Leaf>>;

    /// CT-scan statistics for the LTM tree (slice 9).
    fn ltm_stats(&self) -> Result<LtmStats>;

    // Full-text document bodies (recall's keyword leg). The SQLite
    // repository implements them; the defaults refuse, so a wrapper that
    // doesn't forward them fails loudly instead of silently finding nothing.

    /// Store (or replace) a document's full text, keyed by `data_id`, for
    /// recall's keyword leg. Callers write it before filing the leaf; it is
    /// dropped with the document's last leaf.
    fn put_document_body(&self, _data_id: &str, _title: &str, _body: &str) -> Result<()> {
        anyhow::bail!("this LTM repository does not store document bodies")
    }

    /// Store a document's full text only if it has none yet, or only the
    /// stand-in (title + summary) the v2 migration backfilled; never
    /// overwrite a real text (W3R-7). For redeliveries of unchanged content,
    /// whose leaf may since have been replaced by another writer.
    fn fill_document_body(&self, _data_id: &str, _title: &str, _body: &str) -> Result<()> {
        anyhow::bail!("this LTM repository does not store document bodies")
    }

    /// A document's full text (`None` when it has none, or the repository
    /// keeps no bodies).
    fn document_body(&self, _data_id: &str) -> Result<Option<String>> {
        Ok(None)
    }

    /// Drop a document's full text (forget, W3R-1). A no-op when it has none.
    fn delete_document_body(&self, _data_id: &str) -> Result<()> {
        anyhow::bail!("this LTM repository does not store document bodies")
    }

    /// Leaf node ids whose document text matches the FTS5 `match_query`,
    /// best first, at most `limit`.
    fn search_document_bodies(&self, _match_query: &str, _limit: usize) -> Result<Vec<i64>> {
        anyhow::bail!("this LTM repository does not search document bodies")
    }

    /// The stored embedding of each of `leaf_ids` (ids without a leaf vector
    /// are absent). Hydration copies them into STM, so it needs no model.
    fn leaf_embeddings(
        &self,
        _leaf_ids: &[i64],
    ) -> Result<std::collections::HashMap<i64, Vec<f32>>> {
        anyhow::bail!("this LTM repository does not return leaf embeddings")
    }

    /// The vector distance from `embedding` to each of `leaf_ids` (ids
    /// without a leaf vector are absent).
    fn leaf_distances(
        &self,
        _leaf_ids: &[i64],
        _embedding: &[f32],
    ) -> Result<std::collections::HashMap<i64, f64>> {
        anyhow::bail!("this LTM repository does not compute leaf distances")
    }
}

/// A snapshot of LTM tree health for the metrics CT scan.
#[derive(Debug, Clone, PartialEq)]
pub struct LtmStats {
    pub tree_nodes: i64,
    /// Document leaf nodes (kind = leaf).
    pub leaves: i64,
    pub edges: i64,
    /// Documents sitting in the inbox (unsorted — a placement-quality signal).
    pub inbox_docs: i64,
    /// Leaf nodes with no parent edge (disconnected — a health signal; normally 0).
    pub orphan_leaves: i64,
    /// Longest root-to-node path (tree height).
    pub max_depth: i64,
    pub db_size_bytes: i64,
}
