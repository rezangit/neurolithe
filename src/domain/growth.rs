//! Tree growth — the pure parts: grouping documents by their embeddings and
//! the settings that decide when the tree grows.
//!
//! Growth proposes new concepts from groups of similar documents: a group in
//! the inbox becomes a new branch (spawn), a group inside an overfull branch
//! becomes a sub-branch (split). Groups come from average-linkage clustering
//! of the documents' stored embeddings, cut at
//! [`GrowthSettings::cluster_distance`]. The application layer
//! (`application::tree_growth`) names each group, embeds the concept the same
//! way as a configured branch, and keeps it only if placement would really
//! file the group's documents under it.

use serde::{Deserialize, Serialize};

/// When and how the tree grows (`[ltm.growth]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GrowthSettings {
    /// Smallest group of documents that can become a concept.
    pub min_cluster: usize,
    /// Average-linkage cut, as L2 distance between mean-centered document
    /// embeddings: a group's documents are on average at most this far
    /// apart. `None` = [`DEFAULT_CLUSTER_DISTANCE`].
    pub cluster_distance: Option<f64>,
    /// A branch with at least this many documents filed directly under it is
    /// considered for a split.
    pub split_at: usize,
    /// Two grown concepts whose vectors are within this L2 distance are
    /// merged, and a proposed concept this close to an existing one is not
    /// created. `None` resolves per embedding model.
    pub merge_distance: Option<f64>,
    /// Run growth at daemon start, after the inbox gardener.
    pub auto: bool,
}

impl Default for GrowthSettings {
    fn default() -> Self {
        Self {
            min_cluster: 4,
            cluster_distance: None,
            split_at: 30,
            merge_distance: None,
            auto: false,
        }
    }
}

/// Cluster cut on mean-centered document vectors (see [`centered`]).
/// Centered unit vectors of unrelated documents sit near √2 ≈ 1.41 apart
/// whatever the model, so one value serves every model. Measured on the
/// growth eval (`eval/placement.json`): at 1.25, 7 groups at 86% purity; at
/// 1.30, 12 groups at 76%; below 1.20 almost nothing groups.
pub const DEFAULT_CLUSTER_DISTANCE: f64 = 1.25;

/// Merge distance for an embedding model, between concept vectors (label
/// and examples). For `text-embedding-004`, 0.50: the closest two distinct
/// configured branches of the labelled set are 0.72 apart. Other models get
/// the same share of their placement cutoff.
pub fn default_merge_distance(model: &str, placement_max_distance: f64) -> f64 {
    let bare = model.rsplit(':').next().unwrap_or(model);
    if bare == "text-embedding-004" {
        MERGE_TEXT_EMBEDDING_004
    } else {
        placement_max_distance * MERGE_TEXT_EMBEDDING_004 / 1.10
    }
}

const MERGE_TEXT_EMBEDDING_004: f64 = 0.50;

impl GrowthSettings {
    /// The cluster cut in effect.
    pub fn cluster_distance_for(&self) -> f64 {
        self.cluster_distance.unwrap_or(DEFAULT_CLUSTER_DISTANCE)
    }

    /// The merge distance in effect.
    pub fn merge_distance_for(&self, model: &str, placement_max_distance: f64) -> f64 {
        self.merge_distance
            .unwrap_or_else(|| default_merge_distance(model, placement_max_distance))
    }
}

/// L2 distance between two vectors of the same length.
pub fn l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = (*x - *y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// One merge of the average-linkage dendrogram: clusters `a` and `b`
/// (indices into the input for singletons, `n + k` for the cluster formed by
/// merge `k`) joined at `height` (the average pairwise distance between them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Merge {
    pub a: usize,
    pub b: usize,
    pub height: f64,
}

/// The average-linkage (UPGMA) dendrogram of `points`, by the
/// nearest-neighbour-chain algorithm: O(n²) time and memory. Merges come
/// back in increasing height.
pub fn average_linkage(points: &[Vec<f32>]) -> Vec<Merge> {
    let n = points.len();
    if n < 2 {
        return Vec::new();
    }
    // Full distance matrix between active clusters, indexed by slot.
    let mut d = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let v = l2(&points[i], &points[j]);
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    let mut size = vec![1usize; n];
    let mut active = vec![true; n];
    // The cluster id each slot holds (singleton i, or n + merge index).
    let mut id: Vec<usize> = (0..n).collect();
    let mut merges = Vec::with_capacity(n - 1);
    let mut chain: Vec<usize> = Vec::new();

    while merges.len() < n - 1 {
        if chain.is_empty() {
            chain.push((0..n).find(|&i| active[i]).expect("an active cluster"));
        }
        let top = *chain.last().expect("non-empty chain");
        let prev = (chain.len() >= 2).then(|| chain[chain.len() - 2]);
        // Nearest active neighbour of `top`; prefer the previous chain entry
        // on ties, so the chain terminates.
        let mut best = prev;
        let mut best_d = prev.map(|p| d[top * n + p]).unwrap_or(f64::INFINITY);
        for j in 0..n {
            if j != top && active[j] && d[top * n + j] < best_d {
                best = Some(j);
                best_d = d[top * n + j];
            }
        }
        let nn = best.expect("at least two active clusters");
        if Some(nn) == prev {
            // Reciprocal nearest neighbours: merge `top` into `nn`'s slot.
            chain.pop();
            chain.pop();
            let (a, b) = (nn, top);
            merges.push(Merge {
                a: id[a],
                b: id[b],
                height: best_d,
            });
            let (sa, sb) = (size[a] as f64, size[b] as f64);
            for k in 0..n {
                if active[k] && k != a && k != b {
                    let v = (sa * d[a * n + k] + sb * d[b * n + k]) / (sa + sb);
                    d[a * n + k] = v;
                    d[k * n + a] = v;
                }
            }
            size[a] += size[b];
            active[b] = false;
            id[a] = n + merges.len() - 1;
        } else {
            chain.push(nn);
        }
    }
    // Average linkage is reducible, so sorting by height gives a valid
    // dendrogram order; ids refer to merges by index, so renumber them.
    let mut order: Vec<usize> = (0..merges.len()).collect();
    order.sort_by(|&x, &y| merges[x].height.total_cmp(&merges[y].height));
    let mut rank = vec![0usize; merges.len()];
    for (r, &m) in order.iter().enumerate() {
        rank[m] = r;
    }
    let renumber = |c: usize| if c < n { c } else { n + rank[c - n] };
    order
        .iter()
        .map(|&m| Merge {
            a: renumber(merges[m].a),
            b: renumber(merges[m].b),
            height: merges[m].height,
        })
        .collect()
}

/// Cut the dendrogram of `n` points at `max_height`: the groups of at least
/// `min_size` points, largest first (ties by smallest member), each sorted.
pub fn clusters_at(
    n: usize,
    merges: &[Merge],
    max_height: f64,
    min_size: usize,
) -> Vec<Vec<usize>> {
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for m in merges.iter().filter(|m| m.height <= max_height) {
        let mut joined = std::mem::take(&mut members[m.a]);
        joined.append(&mut std::mem::take(&mut members[m.b]));
        members.push(joined);
    }
    // Clusters formed by merges above the cut still need a slot each.
    let mut groups: Vec<Vec<usize>> = members
        .into_iter()
        .filter(|g| g.len() >= min_size.max(1))
        .map(|mut g| {
            g.sort_unstable();
            g
        })
        .collect();
    groups.sort_by(|x, y| y.len().cmp(&x.len()).then(x[0].cmp(&y[0])));
    groups
}

/// The groups of `points` at `max_height`, at least `min_size` each.
pub fn cluster(points: &[Vec<f32>], max_height: f64, min_size: usize) -> Vec<Vec<usize>> {
    clusters_at(points.len(), &average_linkage(points), max_height, min_size)
}

/// `points` with their mean removed, each renormalized. Documents of one
/// archive share a component (letterheads, addresses, reference numbers)
/// that makes every pair look alike; without it, documents of the same kind
/// stand out. On the labelled set the chance that a same-branch pair is
/// closer than a cross-branch pair rises from 0.66 to 0.78.
pub fn centered(points: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let Some(first) = points.first() else {
        return Vec::new();
    };
    let mut mean = vec![0.0f64; first.len()];
    for p in points {
        mean.iter_mut().zip(p).for_each(|(m, x)| *m += *x as f64);
    }
    let n = points.len() as f64;
    mean.iter_mut().for_each(|m| *m /= n);
    points
        .iter()
        .map(|p| {
            let c: Vec<f64> = p.iter().zip(&mean).map(|(x, m)| *x as f64 - m).collect();
            let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            c.iter().map(|x| (x / norm) as f32).collect()
        })
        .collect()
}

/// A tree-node name for a proposed concept: lowercase words joined by `-`,
/// no `/` (path separator), at most 40 characters. Empty when nothing usable
/// is left.
pub fn concept_slug(name: &str) -> String {
    let mut out = String::new();
    for word in name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let word = word.to_lowercase();
        if out.chars().count() + word.chars().count() + 1 > 40 && !out.is_empty() {
            break;
        }
        if !out.is_empty() {
            out.push('-');
        }
        out.push_str(&word);
    }
    out
}

/// The name, description and examples the chat model proposes for a group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptDraft {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub examples: Vec<String>,
}

impl ConceptDraft {
    /// The texts its match vector is embedded from: the label, then the
    /// examples (as for a configured branch).
    pub fn identity_texts(&self, slug: &str) -> Vec<String> {
        let mut texts = vec![crate::domain::ltm::concept_label(slug, &self.description)];
        texts.extend(
            self.examples
                .iter()
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty()),
        );
        texts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32, y: f32) -> Vec<f32> {
        vec![x, y]
    }

    #[test]
    fn two_tight_groups_and_an_outlier() {
        let pts = vec![
            p(0.0, 0.0),
            p(0.1, 0.0),
            p(0.0, 0.1),
            p(5.0, 5.0),
            p(5.1, 5.0),
            p(5.0, 5.1),
            p(5.1, 5.1),
            p(20.0, 0.0),
        ];
        let groups = cluster(&pts, 1.0, 3);
        assert_eq!(groups, vec![vec![3, 4, 5, 6], vec![0, 1, 2]]);
        // Lower the size floor: the outlier is still alone.
        assert_eq!(cluster(&pts, 1.0, 1).len(), 3);
        // A huge cut joins everything.
        assert_eq!(cluster(&pts, 100.0, 1), vec![(0..8).collect::<Vec<_>>()]);
    }

    #[test]
    fn linkage_heights_increase_and_use_the_average() {
        // 0 and 1 at distance 1; 2 at distance 3 from 1 and 4 from 0.
        let pts = vec![p(0.0, 0.0), p(1.0, 0.0), p(4.0, 0.0)];
        let merges = average_linkage(&pts);
        assert_eq!(merges.len(), 2);
        assert_eq!(merges[0].height, 1.0);
        assert!((merges[1].height - 3.5).abs() < 1e-9);
        assert_eq!(
            (merges[1].a.max(merges[1].b), merges[1].a.min(merges[1].b)),
            (3, 2)
        );
    }

    #[test]
    fn matches_a_naive_upgma_on_random_points() {
        // Deterministic pseudo-random points.
        let mut s = 7u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        let pts: Vec<Vec<f32>> = (0..40).map(|_| vec![rnd(), rnd(), rnd()]).collect();
        let fast: Vec<f64> = average_linkage(&pts).iter().map(|m| m.height).collect();
        // Naive: repeatedly merge the closest pair by average distance.
        let mut groups: Vec<Vec<usize>> = (0..pts.len()).map(|i| vec![i]).collect();
        let mut naive = Vec::new();
        while groups.len() > 1 {
            let mut best = (0, 1, f64::INFINITY);
            for i in 0..groups.len() {
                for j in (i + 1)..groups.len() {
                    let mut sum = 0.0;
                    for &a in &groups[i] {
                        for &b in &groups[j] {
                            sum += l2(&pts[a], &pts[b]);
                        }
                    }
                    let avg = sum / (groups[i].len() * groups[j].len()) as f64;
                    if avg < best.2 {
                        best = (i, j, avg);
                    }
                }
            }
            naive.push(best.2);
            let g = groups.remove(best.1);
            groups[best.0].extend(g);
        }
        naive.sort_by(f64::total_cmp);
        assert_eq!(fast.len(), naive.len());
        for (f, n) in fast.iter().zip(&naive) {
            assert!((f - n).abs() < 1e-9, "{f} vs {n}");
        }
    }

    #[test]
    fn slugs_are_path_safe() {
        assert_eq!(concept_slug("Garden & Plants"), "garden-plants");
        assert_eq!(concept_slug("tax/returns"), "tax-returns");
        assert_eq!(concept_slug("  "), "");
        assert!(concept_slug(&"word ".repeat(30)).chars().count() <= 40);
    }

    #[test]
    fn defaults_resolve_per_model() {
        let s = GrowthSettings::default();
        assert_eq!(s.cluster_distance_for(), DEFAULT_CLUSTER_DISTANCE);
        assert_eq!(s.merge_distance_for("vertex:text-embedding-004", 1.0), 0.50);
        let other = s.merge_distance_for("local:other", 0.96);
        assert!((other - 0.96 * 0.50 / 1.10).abs() < 1e-12);
        let set = GrowthSettings {
            cluster_distance: Some(1.3),
            merge_distance: Some(0.3),
            ..s
        };
        assert_eq!(set.cluster_distance_for(), 1.3);
        assert_eq!(
            set.merge_distance_for("vertex:text-embedding-004", 1.0),
            0.3
        );
    }

    #[test]
    fn centering_removes_the_shared_component() {
        // Two kinds of point sharing a large common offset.
        let pts = vec![
            vec![10.0, 1.0, 0.0],
            vec![10.0, 1.1, 0.0],
            vec![10.0, 0.0, 1.0],
            vec![10.0, 0.0, 1.1],
        ];
        let c = centered(&pts);
        assert!(l2(&c[0], &c[1]) < 0.2);
        assert!(l2(&c[0], &c[2]) > 1.8);
        for v in &c {
            let n: f64 = v.iter().map(|x| (*x as f64).powi(2)).sum();
            assert!((n - 1.0).abs() < 1e-6);
        }
    }
}
