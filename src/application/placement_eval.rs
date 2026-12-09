//! `neurolithe eval-placement`: score how well LTM placement files documents
//! on a labelled set (`eval/placement.json`).
//!
//! The set holds a spine (branch path, description, example kinds of
//! document) and documents, each with the branches it may acceptably be
//! filed under ("inbox" when nothing on the spine fits). Every text is
//! embedded once (optionally cached in a file, so reruns make no embedding
//! calls), then each way of building a concept's match vector is scored by
//! pure vector math:
//!
//! - **top-1**: the nearest concept is an acceptable branch;
//! - **largest branch**: the share of documents whose nearest concept is the
//!   most popular one (a "magnet" branch shows here);
//! - **precision at 60% / 80% filed**: file only the most confident share of
//!   documents (smallest score), the rest to the inbox — how often the filed
//!   ones are right, independent of any one cutoff value.
//!
//! Documents are scored in set order; the variants that learn from filed
//! documents (centroids, hub correction) see only the documents before the
//! current one, as a live store would.

use crate::domain::ports::Embedder;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// One spine branch of the set.
#[derive(Debug, Clone, Deserialize)]
pub struct SetBranch {
    pub path: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub examples: Vec<String>,
}

/// One labelled document.
#[derive(Debug, Clone, Deserialize)]
pub struct SetDocument {
    pub id: String,
    pub text: String,
    pub branches: Vec<String>,
}

/// The labelled set.
#[derive(Debug, Clone, Deserialize)]
pub struct PlacementSet {
    #[serde(default)]
    pub name: String,
    pub spine: Vec<SetBranch>,
    pub documents: Vec<SetDocument>,
}

impl PlacementSet {
    pub fn load(path: &Path) -> Result<Self> {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let set: Self =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        anyhow::ensure!(!set.spine.is_empty(), "the set has no spine");
        for d in &set.documents {
            for b in &d.branches {
                anyhow::ensure!(
                    b == "inbox" || set.spine.iter().any(|s| &s.path == b),
                    "document {} names unknown branch {b}",
                    d.id
                );
            }
        }
        Ok(set)
    }
}

/// Embeddings by text, optionally persisted between runs.
pub struct EmbeddingCache {
    path: Option<std::path::PathBuf>,
    vectors: HashMap<String, Vec<f32>>,
    pub calls: usize,
}

impl EmbeddingCache {
    pub fn open(path: Option<&Path>) -> Result<Self> {
        let vectors = match path {
            Some(p) if p.exists() => serde_json::from_str(&std::fs::read_to_string(p)?)?,
            _ => HashMap::new(),
        };
        Ok(Self {
            path: path.map(Path::to_path_buf),
            vectors,
            calls: 0,
        })
    }

    pub async fn embed(&mut self, embedder: &dyn Embedder, text: &str) -> Result<Vec<f32>> {
        if let Some(v) = self.vectors.get(text) {
            return Ok(v.clone());
        }
        let v = embedder.embed_text(text).await?;
        self.calls += 1;
        self.vectors.insert(text.to_string(), v.clone());
        Ok(v)
    }

    pub fn save(&self) -> Result<()> {
        if let Some(p) = &self.path {
            std::fs::write(p, serde_json::to_string(&self.vectors)?)?;
        }
        Ok(())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

fn normalized(v: &[f64]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    v.iter().map(|x| (x / n) as f32).collect()
}

fn unit(v: &[f32]) -> Vec<f32> {
    normalized(&v.iter().map(|x| *x as f64).collect::<Vec<_>>())
}

/// Cosine distance (1 − cosine similarity) of two vectors.
fn cos_dist(a: &[f32], b: &[f32]) -> f64 {
    let (na, nb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
    1.0 - dot(a, b) / (na * nb).max(1e-12)
}

impl SetBranch {
    /// The branch as configured spine seed.
    pub fn seed(&self) -> crate::domain::ltm::SpineSeed {
        crate::domain::ltm::SpineSeed {
            path: self.path.clone(),
            description: self.description.clone(),
            examples: self.examples.clone(),
        }
    }
}

/// The label text: `name: description` (or the name alone), as embedded
/// for a concept up to 0.9.
pub fn label_text(b: &SetBranch) -> String {
    b.seed().label_text()
}

/// The identity text with the branch's examples appended.
pub fn described_text(b: &SetBranch) -> String {
    if b.examples.is_empty() {
        return label_text(b);
    }
    format!("{} For example: {}.", label_text(b), b.examples.join("; "))
}

/// The embedded set: per branch its label, described and example vectors;
/// per document its vector.
pub struct Embedded {
    pub label: Vec<Vec<f32>>,
    pub described: Vec<Vec<f32>>,
    pub examples: Vec<Vec<Vec<f32>>>,
    pub docs: Vec<Vec<f32>>,
}

pub async fn embed_set(
    set: &PlacementSet,
    embedder: &dyn Embedder,
    cache: &mut EmbeddingCache,
) -> Result<Embedded> {
    let mut e = Embedded {
        label: vec![],
        described: vec![],
        examples: vec![],
        docs: vec![],
    };
    for b in &set.spine {
        e.label
            .push(unit(&cache.embed(embedder, &label_text(b)).await?));
        e.described
            .push(unit(&cache.embed(embedder, &described_text(b)).await?));
        let mut ex = vec![];
        // The same texts the shipped concept vector averages (label first).
        for x in b.seed().identity_texts().iter().skip(1) {
            ex.push(unit(&cache.embed(embedder, x).await?));
        }
        e.examples.push(ex);
    }
    for d in &set.documents {
        e.docs.push(unit(&cache.embed(embedder, &d.text).await?));
    }
    Ok(e)
}

/// How a variant builds and scores concepts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Concept {
    /// One vector from `name: description` (0.9 behaviour).
    Label,
    /// One vector from `name: description` + the examples.
    Described,
    /// The mean of the label vector and each example's vector.
    MeanOfExamples,
    /// Several vectors (label + each example); the nearest one counts.
    Nearest,
}

/// A placement variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Variant {
    pub concept: Concept,
    /// Blend in the mean of the documents filed so far under the concept,
    /// with this weight relative to the identity vector (0 = off).
    pub centroid: f64,
    /// Subtract each concept's mean distance to its `hub_k` nearest
    /// earlier documents (0 = off): a concept near everything loses its
    /// pull.
    pub hub_k: usize,
    /// What of a document is compared.
    pub doc: DocView,
}

/// The document vector placement compares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DocView {
    /// The whole summary's embedding (0.9 behaviour).
    Full,
    /// The summary's embedding minus the mean of the earlier documents'
    /// (what all documents share), and each concept minus the concepts'
    /// mean.
    Centered,
}

impl Variant {
    pub const fn plain(concept: Concept) -> Self {
        Self {
            concept,
            centroid: 0.0,
            hub_k: 0,
            doc: DocView::Full,
        }
    }
    pub const fn with_doc(mut self, doc: DocView) -> Self {
        self.doc = doc;
        self
    }
}

/// One document's outcome under a variant.
#[derive(Debug, Clone, Serialize)]
pub struct Decision {
    pub doc: usize,
    pub branch: usize,
    /// Lower is more confident.
    pub score: f64,
    pub correct: bool,
}

/// Score every document, in order, under `v`.
pub fn run_variant(set: &PlacementSet, e: &Embedded, v: &Variant) -> Vec<Decision> {
    let n = set.spine.len();
    let identity: Vec<Vec<Vec<f32>>> = (0..n)
        .map(|i| match v.concept {
            Concept::Label => vec![e.label[i].clone()],
            Concept::Described => vec![e.described[i].clone()],
            Concept::MeanOfExamples => {
                let mut sum: Vec<f64> = e.label[i].iter().map(|x| *x as f64).collect();
                for ex in &e.examples[i] {
                    for (s, x) in sum.iter_mut().zip(ex) {
                        *s += *x as f64;
                    }
                }
                vec![normalized(&sum)]
            }
            Concept::Nearest => {
                let mut all = vec![e.label[i].clone()];
                all.extend(e.examples[i].iter().cloned());
                all
            }
        })
        .collect();
    let identity: Vec<Vec<Vec<f32>>> = if v.doc == DocView::Centered {
        let dim = e.label[0].len();
        let all: Vec<&Vec<f32>> = identity.iter().flatten().collect();
        let mut mean = vec![0.0f64; dim];
        for c in &all {
            mean.iter_mut()
                .zip(c.iter())
                .for_each(|(m, x)| *m += *x as f64);
        }
        mean.iter_mut().for_each(|m| *m /= all.len() as f64);
        identity
            .iter()
            .map(|vs| {
                vs.iter()
                    .map(|c| {
                        normalized(
                            &c.iter()
                                .zip(&mean)
                                .map(|(x, m)| *x as f64 - m)
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect()
            })
            .collect()
    } else {
        identity
    };
    let mut doc_sum = vec![0.0f64; e.docs[0].len()];
    // Running sum of filed documents per concept.
    let mut filed_sum: Vec<Vec<f64>> = vec![vec![0.0; e.docs[0].len()]; n];
    let mut filed_count = vec![0usize; n];
    let mut out = Vec::with_capacity(e.docs.len());
    let view = |di: usize, doc_sum: &[f64]| -> Vec<f32> {
        match v.doc {
            DocView::Full => e.docs[di].clone(),
            DocView::Centered if di == 0 => e.docs[di].clone(),
            DocView::Centered => normalized(
                &e.docs[di]
                    .iter()
                    .zip(doc_sum)
                    .map(|(x, s)| *x as f64 - s / di as f64)
                    .collect::<Vec<_>>(),
            ),
        }
    };
    let views: Vec<Vec<f32>> = (0..e.docs.len())
        .map(|di| {
            let out = view(di, &doc_sum);
            doc_sum
                .iter_mut()
                .zip(&e.docs[di])
                .for_each(|(s, x)| *s += *x as f64);
            out
        })
        .collect();
    for (di, doc) in views.iter().enumerate() {
        let mut best = (usize::MAX, f64::MAX);
        for c in 0..n {
            let vectors: Vec<Vec<f32>> = if v.centroid > 0.0 && filed_count[c] > 0 {
                identity[c]
                    .iter()
                    .map(|id| {
                        let mean_norm = normalized(&filed_sum[c]);
                        let blended: Vec<f64> = id
                            .iter()
                            .zip(&mean_norm)
                            .map(|(a, b)| *a as f64 + v.centroid * *b as f64)
                            .collect();
                        normalized(&blended)
                    })
                    .collect()
            } else {
                identity[c].clone()
            };
            let mut d = vectors
                .iter()
                .map(|cv| cos_dist(doc, cv))
                .fold(f64::MAX, f64::min);
            if v.hub_k > 0 && di > 0 {
                let mut near: Vec<f64> = views[..di]
                    .iter()
                    .map(|p| {
                        vectors
                            .iter()
                            .map(|cv| cos_dist(p, cv))
                            .fold(f64::MAX, f64::min)
                    })
                    .collect();
                near.sort_by(|a, b| a.total_cmp(b));
                let k = v.hub_k.min(near.len());
                let r = near[..k].iter().sum::<f64>() / k as f64;
                // CSLS: similarity 2·cos(doc, c) − mean cos(c, its k nearest
                // documents); as a distance (halved) d − r/2. A concept close
                // to everything (small r) loses its pull.
                d -= 0.5 * r;
            }
            if d < best.1 {
                best = (c, d);
            }
        }
        let branch = &set.spine[best.0].path;
        out.push(Decision {
            doc: di,
            branch: best.0,
            score: best.1,
            correct: set.documents[di].branches.iter().any(|b| b == branch),
        });
        filed_sum[best.0]
            .iter_mut()
            .zip(doc)
            .for_each(|(s, x)| *s += *x as f64);
        filed_count[best.0] += 1;
    }
    out
}

/// A variant's scores.
#[derive(Debug, Clone, Serialize)]
pub struct VariantScore {
    pub name: String,
    pub top1: usize,
    pub total: usize,
    pub largest_branch: String,
    pub largest_count: usize,
    /// (share filed, correct among filed, filed)
    pub precision: Vec<(f64, usize, usize)>,
    pub misses: Vec<(String, String, Vec<String>)>,
}

pub fn score(set: &PlacementSet, name: &str, decisions: &[Decision]) -> VariantScore {
    let mut counts = vec![0usize; set.spine.len()];
    for d in decisions {
        counts[d.branch] += 1;
    }
    let (li, lc) = counts
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| **c)
        .map(|(i, c)| (i, *c))
        .unwrap_or((0, 0));
    let mut by_conf: Vec<&Decision> = decisions.iter().collect();
    by_conf.sort_by(|a, b| a.score.total_cmp(&b.score));
    let precision = [0.6, 0.8]
        .iter()
        .map(|share| {
            let k = ((decisions.len() as f64) * share).round() as usize;
            (*share, by_conf[..k].iter().filter(|d| d.correct).count(), k)
        })
        .collect();
    VariantScore {
        name: name.to_string(),
        top1: decisions.iter().filter(|d| d.correct).count(),
        total: decisions.len(),
        largest_branch: set.spine[li].path.clone(),
        largest_count: lc,
        precision,
        misses: decisions
            .iter()
            .filter(|d| !d.correct)
            .map(|d| {
                let doc = &set.documents[d.doc];
                (
                    doc.id.clone(),
                    set.spine[d.branch].path.clone(),
                    doc.branches.clone(),
                )
            })
            .collect(),
    }
}

/// The variants compared, by name. "examples" is what 0.10 ships (the
/// mean of the label's and each example's embedding); the others are the
/// alternatives measured against it.
pub fn variants() -> Vec<(String, Variant)> {
    use Concept::*;
    vec![
        ("label (0.9)".into(), Variant::plain(Label)),
        (
            "label, centered".into(),
            Variant::plain(Label).with_doc(DocView::Centered),
        ),
        (
            "label, hub correction".into(),
            Variant {
                hub_k: 10,
                ..Variant::plain(Label)
            },
        ),
        (
            "label, centroid 0.5".into(),
            Variant {
                centroid: 0.5,
                ..Variant::plain(Label)
            },
        ),
        ("described (one text)".into(), Variant::plain(Described)),
        ("examples (0.10)".into(), Variant::plain(MeanOfExamples)),
        (
            "examples, hub correction".into(),
            Variant {
                hub_k: 10,
                ..Variant::plain(MeanOfExamples)
            },
        ),
        ("nearest example".into(), Variant::plain(Nearest)),
    ]
}

/// Run every variant and render a report.
pub async fn run(
    set: &PlacementSet,
    embedder: Arc<dyn Embedder>,
    cache: &mut EmbeddingCache,
    verbose: bool,
) -> Result<String> {
    let e = embed_set(set, embedder.as_ref(), cache).await?;
    cache.save()?;
    let mut out = format!(
        "Placement eval '{}': {} documents, {} branches ({} embedding calls)\n\n",
        set.name,
        set.documents.len(),
        set.spine.len(),
        cache.calls
    );
    out.push_str(&format!(
        "{:<36} {:>8} {:>18} {:>14} {:>14}\n",
        "variant", "top-1", "largest branch", "prec @60%", "prec @80%"
    ));
    let mut details = String::new();
    for (name, v) in variants() {
        let s = score(set, &name, &run_variant(set, &e, &v));
        let p = |i: usize| {
            let (_, c, k) = s.precision[i];
            format!("{c}/{k} {:>3.0}%", 100.0 * c as f64 / k.max(1) as f64)
        };
        out.push_str(&format!(
            "{:<36} {:>4}/{:<3} {:>18} {:>14} {:>14}\n",
            name,
            s.top1,
            s.total,
            format!("{} {}", s.largest_branch, s.largest_count),
            p(0),
            p(1)
        ));
        if verbose {
            details.push_str(&format!("\n{name} misses:\n"));
            for (id, got, want) in &s.misses {
                details.push_str(&format!("  {id}: {got} (want {})\n", want.join("|")));
            }
        }
    }
    out.push_str(
        "\nAt an L2 cutoff (filed correct / filed / sent to the inbox; a \
         document whose branches include inbox is right in the inbox):\n",
    );
    let cutoffs = [0.95, 1.0, 1.05, 1.10, 1.15, 1.20];
    out.push_str(&format!("{:<24}", "variant"));
    for c in cutoffs {
        out.push_str(&format!(" {:>14}", format!("{c:.2}")));
    }
    out.push('\n');
    for (name, v) in variants()
        .into_iter()
        .filter(|(n, _)| n == "label (0.9)" || n == "examples (0.10)" || n == "nearest example")
    {
        let ds = run_variant(set, &e, &v);
        out.push_str(&format!("{name:<24}"));
        for c in cutoffs {
            // cosine distance → L2 between unit vectors.
            let filed: Vec<&Decision> = ds
                .iter()
                .filter(|d| (2.0 * d.score).max(0.0).sqrt() <= c)
                .collect();
            let right = filed.iter().filter(|d| d.correct).count();
            out.push_str(&format!(
                " {:>14}",
                format!("{right}/{} {}", filed.len(), ds.len() - filed.len())
            ));
        }
        out.push('\n');
    }
    out.push_str(&details);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::eval::HashEmbedder;

    /// The committed set loads, every variant runs offline, and the report
    /// lists them all.
    #[tokio::test]
    async fn the_placement_set_runs_offline() {
        let set = PlacementSet::load(Path::new("eval/placement.json")).unwrap();
        assert!(set.documents.len() >= 80);
        assert!(set.spine.iter().all(|b| !b.examples.is_empty()));
        let mut cache = EmbeddingCache::open(None).unwrap();
        let report = run(&set, Arc::new(HashEmbedder { dim: 64 }), &mut cache, true)
            .await
            .unwrap();
        for (name, _) in variants() {
            assert!(report.contains(&name), "{name} missing:\n{report}");
        }
    }

    /// A branch's example texts are the ones the shipped concept vector
    /// averages.
    #[test]
    fn examples_match_the_shipped_identity() {
        let b = SetBranch {
            path: "health".into(),
            description: "Medical.".into(),
            examples: vec!["lab results".into(), " ".into()],
        };
        assert_eq!(
            b.seed().identity_texts(),
            vec!["health: Medical.", "lab results"]
        );
        assert_eq!(label_text(&b), "health: Medical.");
    }
}
