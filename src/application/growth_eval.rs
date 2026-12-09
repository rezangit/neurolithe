//! `neurolithe eval-growth`: score tree growth on the labelled placement set
//! (`eval/placement.json`).
//!
//! Each branch is held out in turn: the spine is the other branches (matched
//! by label and examples, as shipped), every document is placed at the
//! cutoff, and growth runs on what lands in the inbox. A good growth step
//! finds the held-out branch's documents as one group and leaves unrelated
//! inbox documents alone.
//!
//! - **grouping** (no model calls beyond embeddings): at each cluster cut,
//!   the groups of at least `min_cluster` inbox documents, their purity
//!   (members sharing the group's most common branch), and how many of the
//!   held-out branch's inbox documents sit in a group whose majority is that
//!   branch;
//! - **full growth** (with `--chat`): groups are named by the chat model,
//!   embedded and verified exactly as `neurolithe grow` does; reported are
//!   the concepts created, the documents placement then files under them,
//!   and how many of those belong to the held-out branch.

use crate::application::placement_eval::{EmbeddingCache, PlacementSet, embed_set};
use crate::application::tree_growth::{Concept, DraftCache, GrowthPlanner, Leaf, Naming};
use crate::domain::growth::GrowthSettings;
use crate::domain::ports::{ChatModel, Embedder};
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;

fn mean_unit(vs: &[&Vec<f32>]) -> Vec<f32> {
    let dim = vs[0].len();
    let mut sum = vec![0.0f64; dim];
    for v in vs {
        sum.iter_mut()
            .zip(v.iter())
            .for_each(|(s, x)| *s += *x as f64);
    }
    let norm = sum.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    sum.iter().map(|x| (x / norm) as f32).collect()
}

/// Run the eval. `chat` turns on the full-growth table.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    set: &PlacementSet,
    embedder: Arc<dyn Embedder>,
    chat: Option<Arc<dyn ChatModel>>,
    cache: &mut EmbeddingCache,
    drafts: Option<&mut DraftCache>,
    placement_cutoff: f64,
    settings: GrowthSettings,
    model: &str,
    verbose: bool,
) -> Result<String> {
    let e = embed_set(set, embedder.as_ref(), cache).await?;
    cache.save()?;
    let branch_vec: Vec<Vec<f32>> = (0..set.spine.len())
        .map(|i| {
            let mut vs = vec![&e.label[i]];
            vs.extend(e.examples[i].iter());
            mean_unit(&vs)
        })
        .collect();
    let primary: Vec<&str> = set
        .documents
        .iter()
        .map(|d| d.branches[0].as_str())
        .collect();
    let mut out = format!(
        "Growth eval '{}': {} documents, {} branches held out in turn, placement cutoff {placement_cutoff:.2}\n\n",
        set.name,
        set.documents.len(),
        set.spine.len()
    );

    // Per held-out branch: the documents placement sends to the inbox.
    let mut scenarios = Vec::new();
    for h in 0..set.spine.len() {
        let inbox: Vec<usize> = (0..set.documents.len())
            .filter(|&d| {
                let best = (0..set.spine.len())
                    .filter(|&b| b != h)
                    .map(|b| crate::domain::growth::l2(&e.docs[d], &branch_vec[b]))
                    .fold(f64::INFINITY, f64::min);
                best > placement_cutoff
            })
            .collect();
        scenarios.push((h, inbox));
    }

    // Grouping does not depend on the spine: all documents, centered.
    let points = crate::domain::growth::centered(&e.docs);
    let merges = crate::domain::growth::average_linkage(&points);
    out.push_str(&format!(
        "Grouping all documents (mean-centered, min {}): groups / purity / documents in a group led by their own branch / branches leading a group\n",
        settings.min_cluster
    ));
    out.push_str(&format!(
        "{:>6} {:>8} {:>9} {:>12} {:>10}\n",
        "cut", "groups", "purity", "documents", "branches"
    ));
    for cut in [1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40] {
        let groups =
            crate::domain::growth::clusters_at(points.len(), &merges, cut, settings.min_cluster);
        let (mut pure, mut members) = (0, 0);
        let mut led: std::collections::BTreeSet<&str> = Default::default();
        for g in &groups {
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for &i in g {
                *counts.entry(primary[i]).or_default() += 1;
            }
            let (top, n) = counts
                .iter()
                .max_by_key(|(k, n)| (**n, std::cmp::Reverse(**k)))
                .map(|(k, n)| (*k, *n))
                .unwrap();
            pure += n;
            members += g.len();
            led.insert(top);
        }
        out.push_str(&format!(
            "{cut:>6.2} {:>8} {:>8.0}% {:>12} {:>10}\n",
            groups.len(),
            100.0 * pure as f64 / members.max(1) as f64,
            format!("{pure}/{}", set.documents.len()),
            format!("{}/{}", led.len(), set.spine.len())
        ));
    }

    let Some(chat) = chat else {
        out.push_str("\n(full growth skipped: pass --chat to name groups with the chat model)\n");
        return Ok(out);
    };
    let cut = settings.cluster_distance_for();
    let merge = settings.merge_distance_for(model, placement_cutoff);
    out.push_str(&format!(
        "\nFull growth at cut {cut:.2}, merge distance {merge:.2}, each branch held out in turn: concepts created / documents they take / of those, right (a new branch: from the held-out branch; a sub-branch: from its parent)\n"
    ));
    let mut naming = Naming::new(chat, embedder.clone());
    naming.cache = Some(cache);
    naming.drafts = drafts;
    let (mut created, mut filed, mut right, mut held_all, mut recovered) = (0, 0, 0, 0, 0);
    let mut details = String::new();
    for (h, inbox) in &scenarios {
        let held = set.spine[*h].path.as_str();
        let concepts: Vec<Concept> = set
            .spine
            .iter()
            .enumerate()
            .filter(|(b, _)| b != h)
            .map(|(b, br)| Concept {
                id: b as i64,
                name: br.path.clone(),
                parent: Some(-2),
                grown: false,
                vector: branch_vec[b].clone(),
            })
            .collect();
        // Every document, filed where placement puts it (-1 = the inbox).
        let leaves: Vec<Leaf> = (0..set.documents.len())
            .map(|d| {
                let parent = if inbox.contains(&d) {
                    -1
                } else {
                    concepts
                        .iter()
                        .min_by(|a, b| {
                            crate::domain::growth::l2(&e.docs[d], &a.vector)
                                .total_cmp(&crate::domain::growth::l2(&e.docs[d], &b.vector))
                        })
                        .map(|c| c.id)
                        .unwrap_or(-1)
                };
                Leaf {
                    id: d as i64,
                    parent,
                    title: set.documents[d].id.clone(),
                    summary: set.documents[d].text.clone(),
                    vector: e.docs[d].clone(),
                }
            })
            .collect();
        let planner = GrowthPlanner {
            settings,
            cluster_distance: cut,
            merge_distance: merge,
            placement_cutoff,
            min_margin: 0.0,
        };
        let proposals = planner.propose(&concepts, &leaves, -1, &mut naming).await?;
        held_all += primary.iter().filter(|&&p| p == held).count();
        for p in &proposals {
            created += 1;
            filed += p.takes.len();
            // A new branch is right when it takes the held-out branch's
            // documents; a sub-branch when they belong to its parent.
            let want = match p.parent {
                Some(id) => set.spine[id as usize].path.as_str(),
                None => held,
            };
            let r = p
                .takes
                .iter()
                .filter(|&&l| primary[l as usize] == want)
                .count();
            right += r;
            if p.parent.is_none() {
                recovered += r;
            }
            let nearest = concepts
                .iter()
                .map(|c| {
                    (
                        crate::domain::growth::l2(&p.vector, &c.vector),
                        c.name.as_str(),
                    )
                })
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .map(|(d, n)| format!(" [nearest {n} {d:.3}]"))
                .unwrap_or_default();
            if verbose {
                details.push_str(&format!(
                    "  held out {held}: {}'{}'{nearest} gain {:.3} takes {} ({} of {want}): {}\n",
                    p.parent
                        .map(|id| format!("{}/", set.spine[id as usize].path))
                        .unwrap_or_default(),
                    p.name,
                    p.gain,
                    p.takes.len(),
                    r,
                    p.draft.description
                ));
            }
        }
        if verbose && proposals.is_empty() {
            details.push_str(&format!("  held out {held}: nothing proposed\n"));
        }
    }
    if let Some(c) = naming.cache.as_mut() {
        c.save()?;
    }
    if let Some(d) = naming.drafts.as_mut() {
        d.save()?;
    }
    out.push_str(&format!(
        "{created} concepts, {filed} documents taken, {right} right; held-out documents recovered by a new branch: {recovered}/{held_all}\n"
    ));
    out.push_str(&details);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::eval::HashEmbedder;

    /// The committed set runs offline (grouping table only).
    #[tokio::test]
    async fn the_growth_eval_runs_offline() {
        let set = PlacementSet::load(std::path::Path::new("eval/placement.json")).unwrap();
        let mut cache = EmbeddingCache::open(None).unwrap();
        let out = run(
            &set,
            Arc::new(HashEmbedder { dim: 64 }),
            None,
            &mut cache,
            None,
            1.0,
            GrowthSettings::default(),
            "hash",
            false,
        )
        .await
        .unwrap();
        assert!(out.contains("Grouping all documents"), "{out}");
        assert!(out.contains("full growth skipped"), "{out}");
    }
}
