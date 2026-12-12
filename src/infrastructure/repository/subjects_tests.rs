//! Document subjects (see `domain::subjects`): which documents still need
//! theirs, what linking one records, and that a query naming a subject
//! reaches its documents through the graph leg.

use super::*;
use crate::domain::models::RecallOptions;
use crate::domain::subjects::Subject;
use crate::infrastructure::database::init_db;
use crate::infrastructure::schema::init_schema;
use serde_json::json;

fn repo() -> SqliteMemoryRepository {
    let conn = init_db(None as Option<&String>).unwrap();
    init_schema(&conn, 4).unwrap();
    SqliteMemoryRepository::new(conn)
}

fn tenant() -> TenantId {
    TenantId("default".into())
}

fn store(repo: &SqliteMemoryRepository, payload: serde_json::Value, v: [f32; 4]) -> i64 {
    repo.store_node(
        &MemoryNode {
            id: None,
            tenant_id: tenant(),
            source_episode_id: None,
            payload,
            status: "active".into(),
            ccl: "reality".into(),
            is_explicit: true,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        },
        &v,
    )
    .unwrap()
}

fn subject(name: &str, t: &'static str) -> Subject {
    Subject {
        name: name.into(),
        entity_type: t,
    }
}

/// A unit vector `t` of the way from the query's direction to its normal.
fn at(t: f32) -> [f32; 4] {
    let n = (1.0 + t * t).sqrt();
    [1.0 / n, t / n, 0.0, 0.0]
}

fn recall(repo: &SqliteMemoryRepository, q: &str, limit: usize, graph: bool) -> Vec<String> {
    repo.query_facts(
        q,
        &at(0.0),
        &tenant(),
        &TimeFilter::default(),
        &["reality".to_string()],
        limit,
        &RecallOptions {
            graph: Some(graph),
            ..Default::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|r| r.fact)
    .collect()
}

#[test]
fn only_unlinked_documents_are_listed_and_an_empty_list_counts_as_done() {
    let r = repo();
    let a = store(&r, json!({"fact": "Invoice A", "dataId": "doc_a"}), at(0.1));
    let b = store(&r, json!({"fact": "Invoice B", "dataId": "doc_b"}), at(0.2));
    store(&r, json!({"fact": "Ana likes tea"}), at(0.3));

    let ids = |r: &SqliteMemoryRepository| -> Vec<i64> {
        r.documents_without_subjects(&tenant())
            .unwrap()
            .iter()
            .filter_map(|n| n.id)
            .collect()
    };
    assert_eq!(ids(&r), vec![a, b]);

    r.set_document_subjects(&tenant(), a, &[subject("Sunrise Bakery", "organization")])
        .unwrap();
    r.set_document_subjects(&tenant(), b, &[]).unwrap();
    assert!(ids(&r).is_empty());
}

#[test]
fn linking_records_the_names_and_keeps_the_text() {
    let r = repo();
    let a = store(
        &r,
        json!({"fact": "Invoice A", "dataId": "doc_a", "tags": ["bakery"]}),
        at(0.1),
    );
    r.set_document_subjects(
        &tenant(),
        a,
        &[
            subject("Sunrise Bakery", "organization"),
            subject("Ana Ruiz", "person"),
        ],
    )
    .unwrap();
    let node = r.find_document_nodes("doc_a").unwrap().remove(0);
    assert_eq!(node.payload["fact"], "Invoice A");
    assert_eq!(node.payload["tags"], json!(["bakery"]));
    assert_eq!(
        node.payload["subjects"],
        json!(["Sunrise Bakery", "Ana Ruiz"])
    );
    // Linking again adds no second edge.
    r.set_document_subjects(&tenant(), a, &[subject("Sunrise Bakery", "organization")])
        .unwrap();
    let (_, edges) = r.graph_stats(&tenant()).unwrap();
    assert_eq!(edges, 2, "one edge per subject");
}

/// A document whose summary never says the subject's name is found by a
/// query naming it once the two are linked.
#[test]
fn a_query_naming_a_subject_reaches_its_document() {
    let r = repo();
    for i in 0..8 {
        store(
            &r,
            json!({"fact": format!("Parking receipt {i}"), "dataId": format!("doc_p{i}")}),
            at(0.05 * i as f32),
        );
    }
    let visit = store(
        &r,
        json!({"fact": "Cleaning visit and two x-rays, paid by card", "dataId": "doc_visit"}),
        at(1.5),
    );
    let before = recall(&r, "Harbor Dental", 3, true);
    assert!(!before.iter().any(|f| f.contains("x-rays")), "{before:?}");

    r.set_document_subjects(
        &tenant(),
        visit,
        &[subject("Harbor Dental", "organization")],
    )
    .unwrap();
    let on = recall(&r, "Harbor Dental", 3, true);
    assert!(on.iter().any(|f| f.contains("x-rays")), "{on:?}");
    let off = recall(&r, "Harbor Dental", 3, false);
    assert!(!off.iter().any(|f| f.contains("x-rays")), "{off:?}");
}
