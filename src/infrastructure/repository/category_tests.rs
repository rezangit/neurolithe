//! The category leg of recall (see `domain::category`): for a question that
//! names a category, the facts about the people it names, ranked by
//! closeness to the category word.

use super::*;
use crate::domain::models::{CategoryProbe, RecallOptions};
use crate::infrastructure::database::init_db;
use crate::infrastructure::schema::init_schema;
use serde_json::json;

/// Keyword leg off: these tests are about the vector side, and a short fact
/// would otherwise rank first by BM25 alone.
fn repo() -> SqliteMemoryRepository {
    let conn = init_db(None as Option<&String>).unwrap();
    init_schema(&conn, 4).unwrap();
    SqliteMemoryRepository::new(conn).with_ranking(Ranking {
        keyword_weight: 0.0,
        ..Ranking::default()
    })
}

fn tenant() -> TenantId {
    TenantId("default".into())
}

fn fact(repo: &SqliteMemoryRepository, text: &str, v: [f32; 4]) -> i64 {
    repo.store_node(
        &MemoryNode {
            id: None,
            tenant_id: tenant(),
            source_episode_id: None,
            payload: json!({ "fact": text }),
            status: "active".into(),
            ccl: "reality".into(),
            is_explicit: false,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        },
        &v,
    )
    .unwrap()
}

fn link(repo: &SqliteMemoryRepository, fact_id: i64, name: &str, entity_type: &'static str) {
    repo.link_entity(
        &tenant(),
        fact_id,
        &EntityLink {
            label: None,
            name: name.into(),
            entity_type,
            relation: "did".into(),
            ccl: "reality".into(),
            valid_from: None,
            valid_until: None,
        },
    )
    .unwrap();
}

/// The query's direction.
const QUERY: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
/// The category word's direction, far from the query's.
const HOBBY: [f32; 4] = [0.0, 0.0, 1.0, 0.0];

/// A unit vector `t` of the way from the query's direction to its normal.
fn near_query(t: f32) -> [f32; 4] {
    let n = (1.0 + t * t).sqrt();
    [1.0 / n, t / n, 0.0, 0.0]
}

fn recall(
    repo: &SqliteMemoryRepository,
    q: &str,
    limit: usize,
    probe: Option<[f32; 4]>,
    weight: Option<f64>,
) -> Vec<String> {
    repo.query_facts(
        q,
        &QUERY,
        &tenant(),
        &TimeFilter::default(),
        &["reality".to_string()],
        limit,
        &RecallOptions {
            graph: Some(false),
            category: probe.map(|e| CategoryProbe {
                word: "hobbies".into(),
                embedding: e.to_vec(),
            }),
            category_weight: weight,
            ..Default::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|r| r.fact)
    .collect()
}

/// Eight everyday facts about Ana close to the query's vector, one hobby
/// far from it, and another person's hobby.
fn ana_and_ben(r: &SqliteMemoryRepository) {
    for i in 0..8 {
        let id = fact(
            r,
            &format!("Ana mentioned errand number {i}"),
            near_query(0.05 * i as f32),
        );
        link(r, id, "Ana", "person");
    }
    let pottery = fact(r, "Ana took up pottery", [0.0, 0.2, 0.98, 0.0]);
    link(r, pottery, "Ana", "person");
    let chess = fact(r, "Ben plays chess at the club", [0.0, 0.0, 1.0, 0.0]);
    link(r, chess, "Ben", "person");
}

#[test]
fn the_category_leg_finds_a_named_persons_instance_of_the_category() {
    let r = repo();
    ana_and_ben(&r);
    let q = "What hobbies does Ana have?";

    let without = recall(&r, q, 4, None, None);
    assert!(
        !without.iter().any(|f| f.contains("pottery")),
        "{without:?}"
    );

    let with = recall(&r, q, 4, Some(HOBBY), None);
    assert!(with.iter().any(|f| f.contains("pottery")), "{with:?}");
    // Only the named person's facts: Ben's chess, nearer the category word
    // than Ana's pottery, is not taken.
    assert!(!with.iter().any(|f| f.contains("chess")), "{with:?}");
}

#[test]
fn a_zero_weight_or_no_named_subject_leaves_the_ranking_alone() {
    let r = repo();
    ana_and_ben(&r);
    let q = "What hobbies does Ana have?";
    assert_eq!(
        recall(&r, q, 3, Some(HOBBY), Some(0.0)),
        recall(&r, q, 3, None, None)
    );
    let nobody = "What hobbies are there?";
    assert_eq!(
        recall(&r, nobody, 3, Some(HOBBY), None),
        recall(&r, nobody, 3, None, None)
    );
}

#[test]
fn a_named_group_brings_in_its_members_facts() {
    let r = repo();
    for i in 0..8 {
        let id = fact(
            &r,
            &format!("Ana's family paid bill number {i}"),
            near_query(0.05 * i as f32),
        );
        link(&r, id, "Ana's family", "group");
    }
    // Linked only to the kids, whom the graph files under Ana's family.
    let kayak = fact(&r, "The kids went kayaking", [0.0, 0.2, 0.98, 0.0]);
    link(&r, kayak, "Ana's kids", "group");
    let q = "What sports has Ana's family done?";
    assert!(
        !recall(&r, q, 3, None, None)
            .iter()
            .any(|f| f.contains("kayak"))
    );
    let with = recall(&r, q, 3, Some(HOBBY), None);
    assert!(with.iter().any(|f| f.contains("kayak")), "{with:?}");
}
