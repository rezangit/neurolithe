//! The title leg of STM recall (see `domain::title`): a document fact whose
//! heading carries the query's words outranks one that only mentions them.

use super::*;
use crate::domain::models::RecallOptions;
use crate::infrastructure::database::init_db;
use crate::infrastructure::schema::init_schema;
use serde_json::json;

fn repo(title_weight: f64) -> SqliteMemoryRepository {
    let conn = init_db(None as Option<&String>).unwrap();
    init_schema(&conn, 4).unwrap();
    SqliteMemoryRepository::new(conn).with_ranking(Ranking {
        title_weight,
        ..Ranking::default()
    })
}

fn tenant() -> TenantId {
    TenantId("default".into())
}

fn store(repo: &SqliteMemoryRepository, payload: serde_json::Value, v: [f32; 4]) {
    repo.store_node(
        &MemoryNode {
            id: None,
            tenant_id: tenant(),
            source_episode_id: None,
            payload,
            status: "active".into(),
            ccl: "reality".into(),
            is_explicit: false,
            support_count: 1,
            relevance_score: 1.0,
            context_key: None,
        },
        &v,
    )
    .unwrap();
}

fn doc(repo: &SqliteMemoryRepository, data_id: &str, text: &str, v: [f32; 4]) {
    store(
        repo,
        json!({ "fact": text, "tags": [], "dataId": data_id }),
        v,
    );
}

const QUERY: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

fn recall(repo: &SqliteMemoryRepository, q: &str) -> Vec<String> {
    repo.query_facts(
        q,
        &QUERY,
        &tenant(),
        &TimeFilter::default(),
        &["reality".to_string()],
        3,
        &RecallOptions {
            graph: Some(false),
            ..Default::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|r| r.fact)
    .collect()
}

/// A newsletter that mentions the bakery invoice (closest to the query and
/// saying the words more often) and the invoice itself.
fn two_documents(r: &SqliteMemoryRepository) {
    doc(
        r,
        "doc_news",
        "**Neighbourhood Newsletter — Spring**\n\nThe bakery invoice dispute, the \
         bakery invoice reminder and the bakery invoice deadline.",
        [1.0, 0.0, 0.0, 0.0],
    );
    doc(
        r,
        "doc_invoice",
        "**Invoice — Sunrise Bakery**\n\nTwo loaves, one cake. Total 18.50.",
        [0.8, 0.6, 0.0, 0.0],
    );
}

#[test]
fn the_document_titled_by_the_query_comes_first() {
    let r = repo(1.0);
    two_documents(&r);
    let hits = recall(&r, "bakery invoice");
    assert!(
        hits[0].starts_with("**Invoice — Sunrise Bakery**"),
        "{hits:?}"
    );
}

#[test]
fn without_the_title_leg_the_mention_wins() {
    let r = repo(0.0);
    two_documents(&r);
    let hits = recall(&r, "bakery invoice");
    assert!(
        hits[0].starts_with("**Neighbourhood Newsletter"),
        "{hits:?}"
    );
}

/// Dialogue facts (no `dataId`) take no part, so their order is the same
/// with the title leg on or off.
#[test]
fn dialogue_facts_are_not_moved() {
    let order = |w: f64| {
        let r = repo(w);
        store(
            &r,
            json!({ "fact": "Bakery invoice was paid late" }),
            [0.8, 0.6, 0.0, 0.0],
        );
        store(
            &r,
            json!({ "fact": "Ana asked about the bakery" }),
            [1.0, 0.0, 0.0, 0.0],
        );
        recall(&r, "bakery invoice")
    };
    assert_eq!(order(1.0), order(0.0));
}
