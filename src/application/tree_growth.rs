//! Tree growth (ROADMAP item 3): the long-term tree grows its own branches.
//!
//! Three steps, run by `neurolithe grow` (and at daemon start when
//! `[ltm.growth] auto` is on):
//!
//! 1. **Spawn** — the inbox's documents are grouped by their stored
//!    embeddings ([`crate::domain::growth::cluster`]). Each group of at least
//!    `min_cluster` is named by the chat model (a name, a one-line
//!    description, example kinds of document) and becomes a concept under the
//!    root, matched like a configured branch: by the mean of the embeddings
//!    of its label and examples.
//! 2. **Split** — a branch with at least `split_at` documents filed directly
//!    under it is grouped the same way; a group that is not most of the
//!    branch becomes a sub-branch.
//! 3. **Merge** — two grown concepts closer than `merge_distance` become
//!    one; a grown concept left without documents or sub-branches is removed.
//!    Configured branches are never merged or removed.
//!
//! A proposed concept is kept only if placement would really file at least
//! `min_cluster` documents under it, judged by the same cutoff and margin
//! rule as filing (so the tree never holds a branch placement ignores), and
//! only if it is not within `merge_distance` of an existing concept. After a
//! concept is created, the documents placement now files under it move there
//! ([`LtmPlacement::refile_into`]); nothing else moves.
//!
//! Model calls: one chat call and (1 + examples) embedding calls per group
//! considered. None on search or on filing a document.

use crate::application::ltm_placement::LtmPlacement;
use crate::application::placement_eval::EmbeddingCache;
use crate::domain::growth::{ConceptDraft, GrowthSettings, centered, cluster, concept_slug, l2};
use crate::domain::ltm::{LtmRepository, TreeNodeKind};
use crate::domain::ports::{ChatModel, Embedder};
use anyhow::{Result, anyhow};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// A concept as growth sees it.
#[derive(Debug, Clone)]
pub struct Concept {
    pub id: i64,
    pub name: String,
    /// First parent; `None` for a root.
    pub parent: Option<i64>,
    /// Grown (may be merged or removed) rather than configured.
    pub grown: bool,
    pub vector: Vec<f32>,
}

/// A filed document as growth sees it.
#[derive(Debug, Clone)]
pub struct Leaf {
    pub id: i64,
    /// Its one parent (documents filed under several are left out).
    pub parent: i64,
    pub title: String,
    pub summary: String,
    pub vector: Vec<f32>,
}

/// A concept growth would create.
#[derive(Debug, Clone, Serialize)]
pub struct Proposal {
    /// Tree-node name (a slug of the drafted name).
    pub name: String,
    pub draft: ConceptDraft,
    /// Where it goes: `None` under the root (spawn), else the branch it
    /// splits.
    pub parent: Option<i64>,
    #[serde(skip)]
    pub vector: Vec<f32>,
    /// The group it was drafted from.
    pub members: Vec<i64>,
    /// The documents placement would file under it (members or not).
    pub takes: Vec<i64>,
    /// Mean over `takes` of how much closer each is to this concept than to
    /// the nearest existing concept (L2).
    pub gain: f64,
}

/// Names and embeds a proposed concept. `drafts` caches chat replies by
/// input (the eval reuses them between runs).
pub struct Naming<'a> {
    pub chat: Arc<dyn ChatModel>,
    pub embedder: Arc<dyn Embedder>,
    pub cache: Option<&'a mut EmbeddingCache>,
    pub drafts: Option<&'a mut DraftCache>,
    /// Chat calls made (cache misses).
    pub chat_calls: usize,
    /// Embedding calls made (cache misses when cached).
    pub embedding_calls: usize,
}

impl<'a> Naming<'a> {
    pub fn new(chat: Arc<dyn ChatModel>, embedder: Arc<dyn Embedder>) -> Self {
        Self {
            chat,
            embedder,
            cache: None,
            drafts: None,
            chat_calls: 0,
            embedding_calls: 0,
        }
    }

    async fn draft(&mut self, input: &str) -> Result<ConceptDraft> {
        if let Some(d) = self.drafts.as_ref().and_then(|c| c.get(input)) {
            return Ok(d);
        }
        let d = self.chat.describe_concept(input).await?;
        self.chat_calls += 1;
        if let Some(c) = self.drafts.as_mut() {
            c.put(input, &d);
        }
        Ok(d)
    }

    async fn vector(&mut self, texts: &[String]) -> Result<Vec<f32>> {
        let mut sum: Vec<f64> = Vec::new();
        for t in texts {
            let v = match self.cache.as_mut() {
                Some(c) => {
                    let before = c.calls;
                    let v = c.embed(self.embedder.as_ref(), t).await?;
                    self.embedding_calls += c.calls - before;
                    v
                }
                None => {
                    self.embedding_calls += 1;
                    self.embedder.embed_text(t).await?
                }
            };
            if sum.is_empty() {
                sum = vec![0.0; v.len()];
            }
            anyhow::ensure!(v.len() == sum.len(), "embedding dimension changed");
            sum.iter_mut().zip(&v).for_each(|(s, x)| *s += *x as f64);
        }
        let norm = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
        anyhow::ensure!(norm > 0.0, "concept texts embedded to a zero vector");
        Ok(sum.iter().map(|x| (x / norm) as f32).collect())
    }
}

/// Chat drafts by a hash of their input, kept in a JSON file (the eval) or
/// in the store's `meta` table (`neurolithe grow`).
pub struct DraftCache {
    path: Option<std::path::PathBuf>,
    drafts: HashMap<String, ConceptDraft>,
    /// Keys added since opening.
    added: Vec<String>,
}

/// A stable key for a naming input (64-bit FNV-1a, hex).
pub fn draft_key(input: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in input.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

impl DraftCache {
    pub fn open(path: Option<&std::path::Path>) -> Result<Self> {
        let drafts = match path {
            Some(p) if p.exists() => serde_json::from_str(&std::fs::read_to_string(p)?)?,
            _ => HashMap::new(),
        };
        Ok(Self {
            path: path.map(std::path::Path::to_path_buf),
            drafts,
            added: Vec::new(),
        })
    }

    /// A cache over drafts recorded in a store.
    pub fn from_store(entries: Vec<(String, String)>) -> Self {
        let drafts = entries
            .into_iter()
            .filter_map(|(k, v)| Some((k, serde_json::from_str(&v).ok()?)))
            .collect();
        Self {
            path: None,
            drafts,
            added: Vec::new(),
        }
    }

    /// The drafts added since opening, as `(key, JSON)`.
    pub fn new_entries(&self) -> Vec<(String, String)> {
        self.added
            .iter()
            .filter_map(|k| Some((k.clone(), serde_json::to_string(self.drafts.get(k)?).ok()?)))
            .collect()
    }

    fn get(&self, input: &str) -> Option<ConceptDraft> {
        self.drafts.get(&draft_key(input)).cloned()
    }
    fn put(&mut self, input: &str, d: &ConceptDraft) {
        let key = draft_key(input);
        self.drafts.insert(key.clone(), d.clone());
        self.added.push(key);
    }
    pub fn save(&self) -> Result<()> {
        if let Some(p) = &self.path {
            std::fs::write(p, serde_json::to_string(&self.drafts)?)?;
        }
        Ok(())
    }
}

/// How many documents of a group the chat model sees, nearest the group's
/// centre first.
const NAMING_SAMPLE: usize = 12;
/// How much of each summary it sees.
const NAMING_SUMMARY_CHARS: usize = 160;
/// A group holding more than this share of a branch is the branch itself,
/// not a sub-branch.
const SPLIT_MAX_SHARE: f64 = 0.8;
/// A sub-branch takes at most this share of its parent's documents.
const SUB_MAX_TAKE: f64 = 0.5;
/// See [`GrowthPlanner::settle`]: filed further than this share of the
/// cutoff from its branch, a document is loose.
const LOOSE_SHARE: f64 = 0.9;
/// See [`GrowthPlanner::nest_distance`].
const NEST_TO_MERGE: f64 = 1.3;
/// A group with at least this share under one branch belongs to it (a
/// sub-branch candidate); below it, the group is spread over several.
const SPLIT_MIN_SHARE: f64 = 0.8;

fn condense(text: &str, max: usize) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        flat
    } else {
        format!("{}…", flat.chars().take(max).collect::<String>())
    }
}

fn centroid(vs: &[&Vec<f32>]) -> Vec<f32> {
    let mut sum = vec![0.0f64; vs[0].len()];
    for v in vs {
        sum.iter_mut()
            .zip(v.iter())
            .for_each(|(s, x)| *s += *x as f64);
    }
    let n = sum.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    sum.iter().map(|x| (x / n) as f32).collect()
}

/// The chat input for naming a group: existing branch names, the branch the
/// group sits in (for a split), and up to [`NAMING_SAMPLE`] documents
/// nearest the group's centre.
pub fn naming_input(existing: &[String], within: Option<&str>, group: &[&Leaf]) -> String {
    let c = centroid(&group.iter().map(|l| &l.vector).collect::<Vec<_>>());
    let mut order: Vec<&&Leaf> = group.iter().collect();
    order.sort_by(|a, b| l2(&a.vector, &c).total_cmp(&l2(&b.vector, &c)));
    // One document per title, then spread evenly from the centre outwards,
    // so the model sees the group's range (twelve receipts from one shop
    // name a branch after the shop).
    let mut seen = HashSet::new();
    order.retain(|l| seen.insert(l.title.trim().to_lowercase()));
    let step = order.len() as f64 / NAMING_SAMPLE as f64;
    let order: Vec<&&Leaf> = if step > 1.0 {
        (0..NAMING_SAMPLE)
            .map(|i| order[(i as f64 * step) as usize])
            .collect()
    } else {
        order
    };
    let mut s = format!("Existing branches: {}.\n", existing.join(", "));
    if let Some(w) = within {
        s.push_str(&format!(
            "The group is filed under the branch \"{w}\" now; propose a narrower sub-branch of it.\n"
        ));
    }
    s.push_str(&format!("Documents in the group ({}):\n", group.len()));
    for l in order.into_iter().take(NAMING_SAMPLE) {
        s.push_str(&format!(
            "- {} — {}\n",
            condense(&l.title, 80),
            condense(&l.summary, NAMING_SUMMARY_CHARS)
        ));
    }
    s
}

/// The pure part of growth: from concepts and documents in memory, decide
/// what to create, merge and remove. Shared by `neurolithe grow` and the
/// growth eval.
#[derive(Debug, Clone, Copy)]
pub struct GrowthPlanner {
    pub settings: GrowthSettings,
    pub cluster_distance: f64,
    pub merge_distance: f64,
    pub placement_cutoff: f64,
    pub min_margin: f64,
}

/// Where placement would file a vector, among existing concepts and
/// proposals.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    Existing(i64),
    Proposed(usize),
}

impl GrowthPlanner {
    /// Placement over `concepts` (roots excluded) plus `proposals`, with the
    /// cutoff and margin rule: the target, or `None` for the inbox.
    fn place(&self, v: &[f32], concepts: &[Concept], proposals: &[Proposal]) -> Option<Target> {
        let mut scored: Vec<(f64, Target)> = concepts
            .iter()
            .filter(|c| c.parent.is_some())
            .map(|c| (l2(v, &c.vector), Target::Existing(c.id)))
            .chain(
                proposals
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (l2(v, &p.vector), Target::Proposed(i))),
            )
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (best_d, best) = *scored.first()?;
        if best_d > self.placement_cutoff {
            return None;
        }
        if self.min_margin > 0.0
            && let Some((second_d, _)) = scored.get(1)
            && second_d - best_d < self.min_margin
        {
            return None;
        }
        Some(best)
    }

    /// Recompute every proposal's `takes` over `leaves`, then drop those that
    /// take fewer than `min_cluster`, until stable. A sub-branch must also
    /// take at least 80% of its documents from its parent (it narrows the
    /// parent, not reaches across the tree) and at most half of the parent's
    /// documents (else it is most of the parent again). A new top-level
    /// branch must take at least half of its documents loose: from the
    /// inbox, or filed beyond 0.9 × the cutoff from their branch.
    fn settle(&self, concepts: &[Concept], leaves: &[Leaf], proposals: &mut Vec<Proposal>) {
        let parent_of: HashMap<i64, i64> = leaves.iter().map(|l| (l.id, l.parent)).collect();
        let mut size: HashMap<i64, usize> = HashMap::new();
        for l in leaves {
            *size.entry(l.parent).or_default() += 1;
        }
        let vec_of: HashMap<i64, &Vec<f32>> = concepts.iter().map(|c| (c.id, &c.vector)).collect();
        // A document is loose when it is in the inbox (no concept vector) or
        // filed only barely: further than LOOSE_SHARE × the cutoff from its
        // branch.
        let loose: HashSet<i64> = leaves
            .iter()
            .filter(|l| {
                vec_of
                    .get(&l.parent)
                    .is_none_or(|v| l2(&l.vector, v) > LOOSE_SHARE * self.placement_cutoff)
            })
            .map(|l| l.id)
            .collect();
        let narrows = |p: &Proposal| match p.parent {
            // A new top-level branch gathers loose documents; it does not
            // take well-filed ones from their branches.
            None => {
                let n = p.takes.iter().filter(|l| loose.contains(l)).count();
                2 * n >= p.takes.len()
            }
            Some(parent) => {
                let from_parent = p
                    .takes
                    .iter()
                    .filter(|l| parent_of.get(l) == Some(&parent))
                    .count();
                let parent_size = size.get(&parent).copied().unwrap_or(0);
                from_parent as f64 >= SPLIT_MIN_SHARE * p.takes.len() as f64
                    && from_parent as f64 <= SUB_MAX_TAKE * parent_size as f64
            }
        };
        loop {
            for p in proposals.iter_mut() {
                p.takes.clear();
            }
            let mut gains = vec![0.0f64; proposals.len()];
            for l in leaves {
                if let Some(Target::Proposed(i)) = self.place(&l.vector, concepts, proposals) {
                    proposals[i].takes.push(l.id);
                    let existing = concepts
                        .iter()
                        .filter(|c| c.parent.is_some())
                        .map(|c| l2(&l.vector, &c.vector))
                        .fold(f64::INFINITY, f64::min);
                    gains[i] += existing - l2(&l.vector, &proposals[i].vector);
                }
            }
            for (p, g) in proposals.iter_mut().zip(gains) {
                p.gain = g / p.takes.len().max(1) as f64;
            }
            let before = proposals.len();
            proposals.retain(|p| p.takes.len() >= self.settings.min_cluster && narrows(p));
            if proposals.len() == before {
                return;
            }
        }
    }

    /// Within this distance of an existing concept, a new concept is related
    /// to it and nests under it: 1.3 × the merge distance (0.65 for
    /// `text-embedding-004`). On the growth eval, near-duplicates of an
    /// existing branch drafted from its stray documents sit 0.51–0.59 from
    /// it; concepts the spine lacks sit 0.73–0.81 from their nearest branch.
    pub fn nest_distance(&self) -> f64 {
        NEST_TO_MERGE * self.merge_distance
    }

    fn too_close(&self, v: &[f32], concepts: &[Concept], proposals: &[Proposal]) -> bool {
        concepts
            .iter()
            .filter(|c| c.parent.is_some())
            .map(|c| &c.vector)
            .chain(proposals.iter().map(|p| &p.vector))
            .any(|o| l2(v, o) < self.merge_distance)
    }

    /// Draft, embed and check one group; push it to `proposals` when it
    /// passes. `within` is the branch it splits, if any.
    async fn consider(
        &self,
        group: &[&Leaf],
        within: Option<&Concept>,
        concepts: &[Concept],
        leaves: &[Leaf],
        proposals: &mut Vec<Proposal>,
        naming: &mut Naming<'_>,
    ) -> Result<()> {
        let mut existing: Vec<String> = concepts
            .iter()
            .filter(|c| c.parent.is_some())
            .map(|c| c.name.clone())
            .collect();
        existing.extend(proposals.iter().map(|p| p.name.clone()));
        let input = naming_input(&existing, within.map(|w| w.name.as_str()), group);
        let draft = naming.draft(&input).await?;
        let mut name = concept_slug(&draft.name);
        // "shopping/shopping-online-orders" → "shopping/online-orders".
        if let Some(w) = within
            && let Some(rest) = name.strip_prefix(&format!("{}-", w.name))
            && !rest.is_empty()
        {
            name = rest.to_string();
        }
        if name.is_empty() || existing.contains(&name) {
            return Ok(());
        }
        let vector = naming.vector(&draft.identity_texts(&name)).await?;
        if self.too_close(&vector, concepts, proposals) {
            return Ok(());
        }
        // A new top-level concept this close to an existing one is a part of
        // it (documents its branch did not reach): nest it there.
        let parent = match within {
            Some(w) => Some(w.id),
            None => concepts
                .iter()
                .filter(|c| c.parent.is_some())
                .map(|c| (l2(&vector, &c.vector), c.id))
                .filter(|(d, _)| *d < self.nest_distance())
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, id)| id),
        };
        let mut candidate = proposals.clone();
        candidate.push(Proposal {
            name,
            draft,
            parent,
            vector,
            members: group.iter().map(|l| l.id).collect(),
            takes: Vec::new(),
            gain: 0.0,
        });
        self.settle(concepts, leaves, &mut candidate);
        // Keep it only if it survives together with the ones already kept.
        if candidate.len() == proposals.len() + 1 {
            *proposals = candidate;
        }
        Ok(())
    }

    /// Propose concepts from groups of similar documents. Every filed
    /// document is grouped (on mean-centered vectors, see
    /// [`crate::domain::growth::centered`]); a group becomes:
    ///
    /// - a **sub-branch** of branch B when at least 80% of it sits under B,
    ///   B holds at least `split_at` documents, and the group is at most 80%
    ///   of B;
    /// - a **new top-level branch** when half or more of it is in the inbox,
    ///   or when it is spread over several branches (a kind of document the
    ///   spine has no branch for, filed wherever came nearest);
    /// - nothing otherwise (it is its branch already).
    ///
    /// Groups are considered largest first; each is kept only if placement
    /// would file at least `min_cluster` documents under it alongside the
    /// ones kept before.
    pub async fn propose(
        &self,
        concepts: &[Concept],
        leaves: &[Leaf],
        inbox: i64,
        naming: &mut Naming<'_>,
    ) -> Result<Vec<Proposal>> {
        let points = centered(&leaves.iter().map(|l| l.vector.clone()).collect::<Vec<_>>());
        let mut size: HashMap<i64, usize> = HashMap::new();
        for l in leaves {
            *size.entry(l.parent).or_default() += 1;
        }
        let mut proposals = Vec::new();
        for g in cluster(&points, self.cluster_distance, self.settings.min_cluster) {
            let group: Vec<&Leaf> = g.iter().map(|&i| &leaves[i]).collect();
            if let Some(within) = self.place_group(&group, concepts, &size, inbox) {
                self.consider(&group, within, concepts, leaves, &mut proposals, naming)
                    .await?;
            }
        }
        Ok(proposals)
    }

    /// Where a group's concept would go: `Some(None)` top level,
    /// `Some(Some(b))` under branch `b`, `None` not at all.
    fn place_group<'c>(
        &self,
        group: &[&Leaf],
        concepts: &'c [Concept],
        size: &HashMap<i64, usize>,
        inbox: i64,
    ) -> Option<Option<&'c Concept>> {
        let mut by_parent: HashMap<i64, usize> = HashMap::new();
        for l in group {
            *by_parent.entry(l.parent).or_default() += 1;
        }
        let n = group.len() as f64;
        let in_inbox = by_parent.get(&inbox).copied().unwrap_or(0);
        if 2 * in_inbox >= group.len() {
            return Some(None);
        }
        let (top, top_n) = by_parent
            .iter()
            .filter(|(p, _)| **p != inbox)
            .max_by_key(|(p, c)| (**c, std::cmp::Reverse(**p)))
            .map(|(p, c)| (*p, *c))?;
        if (top_n as f64) < SPLIT_MIN_SHARE * n {
            return Some(None); // spread over several branches
        }
        let branch = concepts.iter().find(|c| c.id == top)?;
        let branch_size = size.get(&top).copied().unwrap_or(0);
        if branch_size < self.settings.split_at.max(1) || n > SPLIT_MAX_SHARE * branch_size as f64 {
            return None;
        }
        Some(Some(branch))
    }

    /// Merge: pairs of grown concepts within `merge_distance`, as
    /// `(from, into)` with `into` the one holding more documents; and grown
    /// concepts with nothing under them (to remove). `children` counts each
    /// concept's children (documents and sub-concepts).
    pub fn merges(
        &self,
        concepts: &[Concept],
        children: &HashMap<i64, usize>,
    ) -> (Vec<(i64, i64)>, Vec<i64>) {
        let grown: Vec<&Concept> = concepts.iter().filter(|c| c.grown).collect();
        let count = |id: i64| children.get(&id).copied().unwrap_or(0);
        let mut pairs: Vec<(f64, i64, i64)> = Vec::new();
        for (i, a) in grown.iter().enumerate() {
            for b in &grown[i + 1..] {
                let d = l2(&a.vector, &b.vector);
                // A concept is never merged into its own sub-concept.
                if d < self.merge_distance && a.parent != Some(b.id) && b.parent != Some(a.id) {
                    let (from, into) = if count(a.id) > count(b.id)
                        || (count(a.id) == count(b.id) && a.id < b.id)
                    {
                        (b.id, a.id)
                    } else {
                        (a.id, b.id)
                    };
                    pairs.push((d, from, into));
                }
            }
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut gone: HashSet<i64> = HashSet::new();
        let mut merges = Vec::new();
        for (_, from, into) in pairs {
            if gone.contains(&from) || gone.contains(&into) {
                continue;
            }
            gone.insert(from);
            merges.push((from, into));
        }
        let empty = grown
            .iter()
            .filter(|c| count(c.id) == 0 && !gone.contains(&c.id))
            .map(|c| c.id)
            .collect();
        (merges, empty)
    }
}

/// A created (or, in a dry run, proposed) concept in a growth report.
#[derive(Debug, Clone, Serialize)]
pub struct GrownConcept {
    /// Its path, e.g. `shopping/groceries`.
    pub path: String,
    pub description: String,
    pub examples: Vec<String>,
    /// Documents filed under it (or that would be).
    pub documents: usize,
    /// How much closer they are to it than to their nearest other branch,
    /// on average.
    pub gain: f64,
    /// Where those documents came from: branch → count.
    pub from: BTreeMap<String, usize>,
    /// Titles of its documents, when listed.
    pub titles: Vec<String>,
}

/// What `neurolithe grow` did, or would do.
#[derive(Debug, Clone, Default, Serialize)]
pub struct GrowthReport {
    pub dry_run: bool,
    pub cluster_distance: f64,
    pub merge_distance: f64,
    pub spawned: Vec<GrownConcept>,
    pub split: Vec<GrownConcept>,
    /// `(from, into)` paths.
    pub merged: Vec<(String, String)>,
    pub removed: Vec<String>,
    /// Documents moved (or that would move).
    pub moved: usize,
    pub chat_calls: usize,
    pub embedding_calls: usize,
}

/// Growth for a store, with the settings, placement thresholds and models
/// in effect.
pub fn tree_growth(
    repo: Arc<dyn LtmRepository>,
    thresholds: &crate::domain::thresholds::Thresholds,
    settings: GrowthSettings,
    embedding_model: &str,
    chat: Arc<dyn ChatModel>,
    embedder: Arc<dyn Embedder>,
) -> TreeGrowth {
    let cutoff = thresholds.placement_max_distance.value;
    TreeGrowth {
        placement: LtmPlacement::from_thresholds(repo.clone(), thresholds),
        repo,
        planner: GrowthPlanner {
            settings,
            cluster_distance: settings.cluster_distance_for(),
            merge_distance: settings.merge_distance_for(embedding_model, cutoff),
            placement_cutoff: cutoff,
            min_margin: thresholds.placement_min_margin.value,
        },
        chat,
        embedder,
    }
}

/// Concepts, single-parent leaves, and node names by id.
type Snapshot = (Vec<Concept>, Vec<Leaf>, HashMap<i64, String>);

/// Runs growth against a store.
pub struct TreeGrowth {
    pub repo: Arc<dyn LtmRepository>,
    pub placement: LtmPlacement,
    pub planner: GrowthPlanner,
    pub chat: Arc<dyn ChatModel>,
    pub embedder: Arc<dyn Embedder>,
}

impl TreeGrowth {
    fn snapshot(&self) -> Result<Snapshot> {
        let concepts: Vec<Concept> = self
            .repo
            .concept_vectors()?
            .into_iter()
            .filter_map(|(node, parent, vector)| {
                Some(Concept {
                    id: node.id?,
                    grown: node.kind == TreeNodeKind::Grown,
                    name: node.name,
                    parent,
                    vector,
                })
            })
            .collect();
        let mut leaves = Vec::new();
        for (id, parent, vector) in self.repo.single_parent_leaves()? {
            let node = self.repo.get_node(id)?;
            let (title, summary) = node.map(|n| (n.name, n.summary)).unwrap_or_default();
            leaves.push(Leaf {
                id,
                parent,
                title,
                summary,
                vector,
            });
        }
        let mut paths = HashMap::new();
        for c in &concepts {
            paths.insert(c.id, self.path_of(c.id)?);
        }
        if let Some(inbox) = self.repo.get_inbox()?.and_then(|n| n.id) {
            paths.insert(inbox, "inbox".to_string());
        }
        Ok((concepts, leaves, paths))
    }

    /// `a/b/c` from the root down (first parent at each step; root left out).
    fn path_of(&self, id: i64) -> Result<String> {
        let mut parts = Vec::new();
        let mut cur = Some(id);
        let mut guard = 0;
        while let Some(c) = cur {
            let parents = self.repo.get_parents(c)?;
            if parents.is_empty() {
                break; // the root
            }
            parts.push(
                self.repo
                    .get_node(c)?
                    .map(|n| n.name)
                    .unwrap_or_else(|| format!("#{c}")),
            );
            cur = parents.first().and_then(|p| p.id);
            guard += 1;
            if guard > 64 {
                break;
            }
        }
        parts.reverse();
        Ok(parts.join("/"))
    }

    fn describe(
        &self,
        p: &Proposal,
        leaves: &[Leaf],
        paths: &HashMap<i64, String>,
        list: bool,
    ) -> GrownConcept {
        let by_id: HashMap<i64, &Leaf> = leaves.iter().map(|l| (l.id, l)).collect();
        let mut from = BTreeMap::new();
        let mut titles = Vec::new();
        for id in &p.takes {
            if let Some(l) = by_id.get(id) {
                let src = paths
                    .get(&l.parent)
                    .cloned()
                    .unwrap_or_else(|| format!("#{}", l.parent));
                *from.entry(src).or_insert(0) += 1;
                if list {
                    titles.push(l.title.clone());
                }
            }
        }
        let path = match p.parent.and_then(|id| paths.get(&id)) {
            Some(parent) => format!("{parent}/{}", p.name),
            None => p.name.clone(),
        };
        GrownConcept {
            path,
            description: p.draft.description.clone(),
            examples: p.draft.examples.clone(),
            documents: p.takes.len(),
            gain: p.gain,
            from,
            titles,
        }
    }

    /// Grow the tree (see the module docs). With `dry_run` nothing is
    /// written; the chat and embedding calls are still made, to show what
    /// would be created. `list` adds the titles of each new concept's
    /// documents to the report.
    pub async fn grow(&self, dry_run: bool, list: bool) -> Result<GrowthReport> {
        let root = self
            .repo
            .get_roots()?
            .into_iter()
            .find(|n| n.name == "root")
            .and_then(|n| n.id)
            .ok_or_else(|| anyhow!("no root node — spine not seeded"))?;
        let inbox = self
            .repo
            .get_inbox()?
            .and_then(|n| n.id)
            .ok_or_else(|| anyhow!("no inbox node — spine not seeded"))?;
        // Chat replies recorded by an earlier (dry) run are reused, so the
        // real run names the same groups the same way.
        let mut drafts = DraftCache::from_store(self.repo.growth_drafts()?);
        let mut naming = Naming::new(self.chat.clone(), self.embedder.clone());
        naming.drafts = Some(&mut drafts);
        let mut report = GrowthReport {
            dry_run,
            cluster_distance: self.planner.cluster_distance,
            merge_distance: self.planner.merge_distance,
            ..Default::default()
        };

        // 1 + 2: new branches and sub-branches, judged together.
        let (concepts, leaves, paths) = self.snapshot()?;
        let all = self
            .planner
            .propose(&concepts, &leaves, inbox, &mut naming)
            .await?;
        for p in &all {
            let g = self.describe(p, &leaves, &paths, list);
            if p.parent.is_none() {
                report.spawned.push(g);
            } else {
                report.split.push(g);
            }
        }
        report.moved = all.iter().map(|p| p.takes.len()).sum();
        report.chat_calls = naming.chat_calls;
        report.embedding_calls = naming.embedding_calls;
        drop(naming);
        self.repo.put_growth_drafts(&drafts.new_entries())?;
        if dry_run {
            let (merges, empty) = self
                .planner
                .merges(&concepts, &self.child_counts(&concepts)?);
            report.merged = merges
                .iter()
                .map(|(f, i)| (paths[f].clone(), paths[i].clone()))
                .collect();
            report.removed = empty.iter().map(|id| paths[id].clone()).collect();
            return Ok(report);
        }

        let mut created = HashSet::new();
        for p in &all {
            let parent = p.parent.unwrap_or(root);
            let definition = p.draft.identity_texts(&p.name).join("\n");
            let id = self
                .repo
                .create_grown_concept(parent, &p.name, &definition, &p.vector)?;
            created.insert(id);
        }
        if !created.is_empty() {
            report.moved = self.placement.refile_into(&created, false)?.moved;
        }

        // 3: merge and remove, on the tree as it is now.
        let (concepts, _, paths) = self.snapshot()?;
        let (merges, empty) = self
            .planner
            .merges(&concepts, &self.child_counts(&concepts)?);
        for (from, into) in merges {
            report
                .merged
                .push((paths[&from].clone(), paths[&into].clone()));
            self.placement.merge_concepts(from, into)?;
        }
        for id in empty {
            report.removed.push(paths[&id].clone());
            self.placement.remove_empty_concept(id)?;
        }
        Ok(report)
    }

    fn child_counts(&self, concepts: &[Concept]) -> Result<HashMap<i64, usize>> {
        let mut out = HashMap::new();
        for c in concepts {
            out.insert(c.id, self.repo.get_children(c.id)?.len());
        }
        Ok(out)
    }
}

/// Render a growth report as text.
pub fn render(report: &GrowthReport) -> String {
    let verb = if report.dry_run {
        "Would create"
    } else {
        "Created"
    };
    let mut s = format!(
        "{verb} {} branch(es) and {} sub-branch(es); {} document(s) {} (cluster cut {:.2}, merge distance {:.2}; {} chat and {} embedding call(s))\n",
        report.spawned.len(),
        report.split.len(),
        report.moved,
        if report.dry_run {
            "would move"
        } else {
            "moved"
        },
        report.cluster_distance,
        report.merge_distance,
        report.chat_calls,
        report.embedding_calls,
    );
    for g in report.spawned.iter().chain(&report.split) {
        let from: Vec<String> = g
            .from
            .iter()
            .map(|(k, n)| format!("{n} from {k}"))
            .collect();
        s.push_str(&format!(
            "  {} — {} document(s), {:.3} closer: {}\n    {}\n    examples: {}\n",
            g.path,
            g.documents,
            g.gain,
            from.join(", "),
            g.description,
            g.examples.join("; ")
        ));
        for t in &g.titles {
            s.push_str(&format!("      · {}\n", condense(t, 100)));
        }
    }
    let merge_verb = if report.dry_run {
        "would merge"
    } else {
        "merged"
    };
    for (from, into) in &report.merged {
        s.push_str(&format!("  {merge_verb} {from} into {into}\n"));
    }
    let remove_verb = if report.dry_run {
        "would remove"
    } else {
        "removed"
    };
    for r in &report.removed {
        s.push_str(&format!("  {remove_verb} empty {r}\n"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::ltm::{Provenance, TreeEdge, TreeNode};
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::ltm_repository::SqliteLtmRepository;
    use crate::infrastructure::schema::init_ltm_schema;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const DIM: usize = 8;

    fn unit(v: [f32; DIM]) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    /// Words point at axes: 0 health, 1 home, 2 boating, 4 dental (also
    /// health); anything else adds a little of the shared axis 7.
    struct AxisEmbedder;

    #[async_trait::async_trait]
    impl Embedder for AxisEmbedder {
        async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
            let mut v = [0.0f32; DIM];
            for w in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
                match w {
                    "health" | "clinic" | "medical" => v[0] += 1.0,
                    "home" | "rent" => v[1] += 1.0,
                    "boating" | "sailing" | "kayak" | "boat" => v[2] += 1.0,
                    "dental" | "dentist" | "teeth" => {
                        v[0] += 1.0;
                        v[4] += 1.0;
                    }
                    "" => {}
                    _ => v[7] += 0.05,
                }
            }
            Ok(unit(v))
        }
    }

    /// Names a group by the kind of document it lists.
    struct Namer {
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ChatModel for Namer {
        async fn extract_facts(
            &self,
            _: &str,
            _: &[crate::domain::models::CclDefinition],
        ) -> Result<Vec<crate::domain::ports::ExtractedFact>> {
            Ok(vec![])
        }
        async fn generate_ccl_description(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        async fn compress_context(&self, m: &str) -> Result<String> {
            Ok(m.to_string())
        }
        async fn describe_concept(&self, input: &str) -> Result<ConceptDraft> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (name, description, examples) = if input.contains("boat trip") {
                (
                    "Boating",
                    "boating and sailing",
                    vec!["kayak rental", "sailing club"],
                )
            } else if input.contains("dental visit") {
                (
                    "Dental care",
                    "dental health",
                    vec!["dentist visit", "teeth cleaning"],
                )
            } else {
                // Clinic visits: the health branch again.
                (
                    "Clinic visits",
                    "medical clinic health",
                    vec!["clinic visit"],
                )
            };
            Ok(ConceptDraft {
                name: name.into(),
                description: description.into(),
                examples: examples.into_iter().map(String::from).collect(),
            })
        }
    }

    struct Store {
        repo: Arc<SqliteLtmRepository>,
        health: i64,
        inbox: i64,
    }

    /// root → health [e0], home [e1], inbox. Health holds 24 clinic visits and
    /// 10 dental visits; the inbox holds 5 boat trips and 2 unrelated notes.
    fn store() -> Store {
        let conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&conn, DIM).unwrap();
        let repo = Arc::new(SqliteLtmRepository::new(conn));
        let root = repo
            .create_node(&TreeNode::new("root", "", TreeNodeKind::Spine), None)
            .unwrap();
        let mut axis = [0.0f32; DIM];
        axis[0] = 1.0;
        let health = repo
            .create_node(
                &TreeNode::new("health", "", TreeNodeKind::Spine),
                Some(&unit(axis)),
            )
            .unwrap();
        let mut axis = [0.0f32; DIM];
        axis[1] = 1.0;
        let home = repo
            .create_node(
                &TreeNode::new("home", "", TreeNodeKind::Spine),
                Some(&unit(axis)),
            )
            .unwrap();
        let inbox = repo
            .create_node(&TreeNode::new("inbox", "", TreeNodeKind::Inbox), None)
            .unwrap();
        for c in [health, home, inbox] {
            repo.add_edge(&TreeEdge::new(root, c)).unwrap();
        }
        let file = |title: String, v: Vec<f32>, parent: i64| {
            repo.create_leaf_node(
                &TreeNode::new(
                    title.clone(),
                    format!("{title} summary"),
                    TreeNodeKind::Leaf,
                ),
                &v,
                &format!("doc_{title}"),
                &Provenance {
                    source: "test".into(),
                    ingested_at: None,
                    confidence: 1.0,
                },
                parent,
                None,
            )
            .unwrap();
        };
        let j = |i: usize| 0.02 * i as f32;
        for i in 0..24 {
            file(
                format!("clinic visit {i}"),
                unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, j(i), 0.5]),
                health,
            );
        }
        for i in 0..10 {
            file(
                format!("dental visit {i}"),
                unit([1.0, 0.0, 0.0, 0.0, 0.9, j(i), 0.0, 0.5]),
                health,
            );
        }
        for i in 0..5 {
            file(
                format!("boat trip {i}"),
                unit([0.0, 0.0, 0.6, j(i), 0.0, 0.0, 0.0, 0.8]),
                inbox,
            );
        }
        file(
            "note a".into(),
            unit([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2]),
            inbox,
        );
        file(
            "note b".into(),
            unit([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2]),
            inbox,
        );
        Store {
            repo,
            health,
            inbox,
        }
    }

    fn growth(repo: Arc<SqliteLtmRepository>, namer: Arc<Namer>) -> TreeGrowth {
        let ltm: Arc<dyn LtmRepository> = repo;
        let settings = GrowthSettings::default();
        TreeGrowth {
            placement: LtmPlacement::new(ltm.clone(), 1.10),
            repo: ltm,
            planner: GrowthPlanner {
                settings,
                cluster_distance: settings.cluster_distance_for(),
                merge_distance: 0.50,
                placement_cutoff: 1.10,
                min_margin: 0.0,
            },
            chat: namer,
            embedder: Arc::new(AxisEmbedder),
        }
    }

    fn namer() -> Arc<Namer> {
        Arc::new(Namer {
            calls: AtomicUsize::new(0),
        })
    }

    fn grown(repo: &SqliteLtmRepository) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = repo
            .concept_vectors()
            .unwrap()
            .into_iter()
            .filter(|(n, _, _)| n.kind == TreeNodeKind::Grown)
            .map(|(n, _, _)| {
                let id = n.id.unwrap();
                (n.name, repo.get_children(id).unwrap().len())
            })
            .collect();
        out.sort();
        out
    }

    #[tokio::test]
    async fn grows_a_branch_from_the_inbox_and_a_sub_branch_from_a_big_one() {
        let s = store();
        let namer = namer();
        let g = growth(s.repo.clone(), namer.clone());

        let dry = g.grow(true, true).await.unwrap();
        let spawned: Vec<(&str, usize)> = dry
            .spawned
            .iter()
            .map(|c| (c.path.as_str(), c.documents))
            .collect();
        let split: Vec<(&str, usize)> = dry
            .split
            .iter()
            .map(|c| (c.path.as_str(), c.documents))
            .collect();
        assert_eq!(spawned, vec![("boating", 5)]);
        assert_eq!(split, vec![("health/dental-care", 10)]);
        assert_eq!(dry.moved, 15);
        // The clinic group is the health branch again: drafted, not kept.
        assert_eq!(namer.calls.load(Ordering::Relaxed), 3);
        // A dry run writes no concept.
        assert!(grown(&s.repo).is_empty());

        // The real run reuses the dry run's names: no chat calls.
        let done = g.grow(false, false).await.unwrap();
        assert_eq!(namer.calls.load(Ordering::Relaxed), 3);
        assert_eq!(done.moved, 15);
        assert_eq!(
            grown(&s.repo),
            vec![("boating".to_string(), 5), ("dental-care".to_string(), 10)]
        );
        assert_eq!(s.repo.get_children(s.health).unwrap().len(), 24 + 1);
        assert_eq!(s.repo.get_children(s.inbox).unwrap().len(), 2);
        let defs = s.repo.concept_definitions().unwrap();
        assert_eq!(defs.len(), 2);
        assert!(
            defs.iter()
                .any(|(_, d)| d == "boating: boating and sailing\nkayak rental\nsailing club")
        );

        // Settled: nothing more to grow, and placement agrees with the tree.
        let again = g.grow(true, false).await.unwrap();
        assert!(
            again.spawned.is_empty() && again.split.is_empty(),
            "{again:?}"
        );
        assert_eq!(g.placement.refile(true).unwrap().moved, 0);
    }

    #[tokio::test]
    async fn a_grown_concept_is_reembedded_from_its_definition() {
        let s = store();
        let g = growth(s.repo.clone(), namer());
        g.grow(false, false).await.unwrap();
        let ltm: Arc<dyn LtmRepository> = s.repo.clone();
        let embedder: Arc<dyn Embedder> = Arc::new(AxisEmbedder);
        // The first sync embeds the test root (it has no vector); after it,
        // everything is in step.
        crate::application::ltm_placement::sync_concept_vectors(&ltm, &embedder, DIM, &[])
            .await
            .unwrap();
        assert_eq!(
            crate::application::ltm_placement::sync_concept_vectors(&ltm, &embedder, DIM, &[])
                .await
                .unwrap(),
            0
        );
        // After `reembed` forgets the identities, both come back from their
        // definitions.
        s.repo.clear_concept_identities().unwrap();
        assert_eq!(
            crate::application::ltm_placement::sync_concept_vectors(&ltm, &embedder, DIM, &[])
                .await
                .unwrap(),
            2
        );
    }

    fn concept(id: i64, grown: bool, v: [f32; DIM]) -> Concept {
        Concept {
            id,
            name: format!("c{id}"),
            parent: Some(0),
            grown,
            vector: unit(v),
        }
    }

    #[test]
    fn near_grown_concepts_merge_into_the_fuller_one_and_empty_ones_go() {
        let planner = GrowthPlanner {
            settings: GrowthSettings::default(),
            cluster_distance: 1.25,
            merge_distance: 0.5,
            placement_cutoff: 1.1,
            min_margin: 0.0,
        };
        let concepts = vec![
            concept(1, true, [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            concept(2, true, [1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
            // Configured: never merged, even when close.
            concept(3, false, [1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0]),
            concept(4, true, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            concept(5, false, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        ];
        let children = HashMap::from([(1, 3), (2, 7), (3, 9), (4, 0), (5, 0)]);
        let (merges, empty) = planner.merges(&concepts, &children);
        assert_eq!(merges, vec![(1, 2)]);
        assert_eq!(empty, vec![4]);
    }

    #[test]
    fn naming_input_spreads_over_the_group_and_skips_repeated_titles() {
        let leaves: Vec<Leaf> = (0..40)
            .map(|i| Leaf {
                id: i,
                parent: 0,
                title: if i < 30 {
                    "Shop receipt".into()
                } else {
                    format!("Order {i}")
                },
                summary: "s".into(),
                vector: unit([1.0, 0.01 * i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            })
            .collect();
        let group: Vec<&Leaf> = leaves.iter().collect();
        let input = naming_input(&["a".into()], Some("shopping"), &group);
        assert_eq!(input.matches("Shop receipt").count(), 1);
        assert!(input.contains("\"shopping\""));
        assert!(input.contains("(40)"));
        assert_eq!(input.lines().filter(|l| l.starts_with("- ")).count(), 11);
    }
}
