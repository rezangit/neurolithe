//! The fact graph: one node per entity key, one edge per link, and the
//! graph leg of recall (what it adds, and what it can't do).

use super::*;
use crate::domain::models::RecallOptions;
use crate::infrastructure::database::init_db;
use crate::infrastructure::schema::init_schema;
use serde_json::json;

fn repo(ranking: Ranking) -> SqliteMemoryRepository {
    let conn = init_db(None as Option<&String>).unwrap();
    init_schema(&conn, 4).unwrap();
    SqliteMemoryRepository::new(conn).with_ranking(ranking)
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

fn link(repo: &SqliteMemoryRepository, fact_id: i64, name: &str, relation: &str) {
    repo.link_entity(
        &tenant(),
        fact_id,
        &EntityLink {
            label: None,
            name: name.into(),
            entity_type: "person",
            relation: relation.into(),
            ccl: "reality".into(),
            valid_from: None,
            valid_until: None,
        },
    )
    .unwrap();
}

fn recall(
    repo: &SqliteMemoryRepository,
    q: &str,
    v: [f32; 4],
    limit: usize,
    graph: Option<bool>,
) -> Vec<String> {
    repo.query_facts(
        q,
        &v,
        &tenant(),
        &TimeFilter::default(),
        &["reality".to_string()],
        limit,
        &RecallOptions {
            graph,
            ..Default::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|r| r.fact)
    .collect()
}

/// A unit vector `t` of the way from the query's direction to its normal.
fn at(t: f32) -> [f32; 4] {
    let n = (1.0 + t * t).sqrt();
    [1.0 / n, t / n, 0.0, 0.0]
}

#[test]
fn names_with_one_key_are_one_node_and_links_are_not_repeated() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Ana's kids love the beach", at(0.0));
    let b = fact(&r, "Ana's children painted a fox", at(0.1));
    link(&r, a, "Ana's kids", "is about");
    link(&r, b, "ana's children", "is about");
    link(&r, b, "ana's children", "is about");
    link(&r, b, "the", "is about"); // no key: no link
    // One "Ana's kids" node, linked up to "Ana's family" and on to "Ana".
    let (nodes, edges) = r.graph_stats(&tenant()).unwrap();
    assert_eq!((nodes, edges), (3, 4));
    // The entity has no vector, so it takes no KNN slot.
    let vectors: i64 = r
        .conn
        .query_row("SELECT COUNT(*) FROM vec_nodes", [], |row| row.get(0))
        .unwrap();
    assert_eq!(vectors, 2);
}

#[test]
fn periods_are_shared_by_month() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Ana hiked", at(0.0));
    let b = fact(&r, "Ben moved", at(0.1));
    r.link_period(&tenant(), a, "2023-07-08", "2023-07-09", "reality")
        .unwrap();
    r.link_period(&tenant(), b, "2023-06-25", "2023-07-02", "reality")
        .unwrap();
    // July shared; June only for b.
    assert_eq!(r.graph_stats(&tenant()).unwrap(), (2, 3));
}

/// Ten facts nearer the query than the target, one fact (`Leo started
/// violin lessons`) fourth by vector and without the query's words. Off,
/// two results leave it out; on, its link to the entity the query names
/// lifts it into them.
fn leo_store(ranking: Ranking) -> SqliteMemoryRepository {
    let r = repo(ranking);
    for i in 0..10 {
        let t = 0.1 * i as f32;
        let t = if i >= 3 { t + 0.1 } else { t };
        fact(&r, &format!("Item {i} is stored on shelf {i}"), at(t));
    }
    let violin = fact(&r, "He started violin lessons", at(0.35));
    link(&r, violin, "Leo", "is about");
    r
}

#[test]
fn the_graph_leg_finds_a_fact_through_what_the_query_names() {
    let r = leo_store(Ranking::default());
    let off = recall(&r, "What does Leo do?", at(0.0), 2, Some(false));
    assert!(!off.iter().any(|f| f.contains("violin")), "{off:?}");
    let on = recall(&r, "What does Leo do?", at(0.0), 2, None);
    assert!(on.iter().any(|f| f.contains("violin")), "{on:?}");
}

#[test]
fn graph_weight_zero_or_graph_false_is_the_old_ranking() {
    let off_cfg = repo_results(Ranking {
        graph_weight: 0.0,
        ..Ranking::default()
    });
    let off_call = {
        let r = leo_store(Ranking::default());
        recall(&r, "What does Leo do?", at(0.0), 5, Some(false))
    };
    assert_eq!(off_cfg, off_call);
    // `graph: true` turns it on even when the configuration has it off.
    let r = leo_store(Ranking {
        graph_weight: 0.0,
        ..Ranking::default()
    });
    let on = recall(&r, "What does Leo do?", at(0.0), 2, Some(true));
    assert!(on.iter().any(|f| f.contains("violin")), "{on:?}");
}

fn repo_results(ranking: Ranking) -> Vec<String> {
    let r = leo_store(ranking);
    recall(&r, "What does Leo do?", at(0.0), 5, None)
}

/// A wrong link can't put a fact on top: a fact found only through the
/// graph, however specific its link, ranks below a fact the other legs
/// rank first.
#[test]
fn one_wrong_link_does_not_reach_the_top() {
    let r = repo(Ranking::default());
    let right = fact(&r, "Leo plays chess at school", at(0.0));
    for i in 0..12 {
        fact(
            &r,
            &format!("Shelf {i} holds boxes"),
            at(0.2 + 0.1 * i as f32),
        );
    }
    // Far from the query, no shared words, linked to Leo by mistake.
    let wrong = fact(&r, "The boiler was serviced", [0.0, 0.0, 1.0, 0.0]);
    link(&r, wrong, "Leo", "is about");
    let _ = right;
    let hits = recall(&r, "What does Leo play?", at(0.0), 3, None);
    assert_eq!(hits[0], "Leo plays chess at school", "{hits:?}");
    // It may enter the list lower down; it never leads it.
    assert_ne!(hits[0], "The boiler was serviced");
}

/// A node linked to most facts (a speaker) counts for little: the fact
/// linked to the specific node the query names wins the graph leg.
#[test]
fn hubs_are_discounted() {
    let r = repo(Ranking::default());
    let mut ids = Vec::new();
    for i in 0..16 {
        let id = fact(&r, &format!("Fact number {i}"), [0.0, 0.0, 1.0, 0.0]);
        if i < 8 {
            link(&r, id, "Ana", "is about");
        }
        ids.push(id);
    }
    link(&r, ids[5], "Riverside shelter", "volunteers at");
    let seeds = graph_leg::graph_seeds(
        &r.conn,
        &tenant(),
        "Did Ana volunteer at the Riverside shelter?",
        &[],
    )
    .unwrap();
    assert_eq!(seeds.len(), 2, "{seeds:?}");
    // Strongest first: the shelter (one fact of 16) over Ana (half of them).
    let (shelter, ana) = (seeds[0].1, seeds[1].1);
    assert!(shelter > 0.99 && ana < 0.3, "{seeds:?}");
    // Equal vectors, no shared words: the vector leg ranks by id, so off,
    // facts 0-2 fill three slots; on, the shelter fact (6th by vector) joins.
    let q = "Did Ana volunteer at the Riverside shelter?";
    let off = recall(&r, q, [0.0, 0.0, 1.0, 0.0], 3, Some(false));
    assert!(!off.contains(&"Fact number 5".to_string()), "{off:?}");
    let on = recall(&r, q, [0.0, 0.0, 1.0, 0.0], 3, None);
    assert!(on.contains(&"Fact number 5".to_string()), "{on:?}");
}

#[test]
fn a_period_the_query_names_seeds_the_graph() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Kim ran a half marathon", at(0.0));
    r.link_period(&tenant(), a, "2023-07-08", "2023-07-09", "reality")
        .unwrap();
    let seeds =
        graph_leg::graph_seeds(&r.conn, &tenant(), "What did Kim do in July 2023?", &[]).unwrap();
    assert_eq!(seeds.len(), 1);
    assert!(
        graph_leg::graph_seeds(&r.conn, &tenant(), "What did Kim do in August 2023?", &[])
            .unwrap()
            .is_empty()
    );
}

fn link_as(repo: &SqliteMemoryRepository, fact_id: i64, name: &str, t: &'static str) {
    repo.link_entity(
        &tenant(),
        fact_id,
        &EntityLink {
            label: Some("took part in".into()),
            name: name.into(),
            entity_type: t,
            relation: "did".into(),
            ccl: "reality".into(),
            valid_from: None,
            valid_until: None,
        },
    )
    .unwrap();
}

/// Ten distractors nearer the query, and a fact about "Ana's kids" that
/// shares no word with a question about Ana's family: the group link from
/// the kids to the family carries the question to it.
fn family_store() -> SqliteMemoryRepository {
    let r = repo(Ranking::default());
    for i in 0..10 {
        let t = 0.1 * i as f32;
        let t = if i >= 3 { t + 0.1 } else { t };
        fact(&r, &format!("Item {i} is stored on shelf {i}"), at(t));
    }
    let pottery = fact(&r, "They made clay bowls at a pottery workshop", at(0.35));
    link_as(&r, pottery, "Ana's kids", "group");
    let museum = fact(&r, "The museum trip was a hit", at(0.36));
    link_as(&r, museum, "Ana's family", "group");
    r
}

#[test]
fn a_question_about_a_family_reaches_facts_about_its_kids() {
    let r = family_store();
    let q = "What has Ana's family done together?";
    let off = recall(&r, q, at(0.0), 3, Some(false));
    assert!(!off.iter().any(|f| f.contains("pottery")), "{off:?}");
    let on = recall(&r, q, at(0.0), 3, None);
    assert!(on.iter().any(|f| f.contains("pottery")), "{on:?}");
    assert!(on.iter().any(|f| f.contains("museum")), "{on:?}");
}

#[test]
fn two_owners_never_share_a_group() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Ana's kids like the beach", at(0.0));
    let b = fact(&r, "Ben's kids like the zoo", at(0.1));
    link_as(&r, a, "Ana's kids", "group");
    link_as(&r, b, "Ben's kids", "group");
    let keys: Vec<String> = {
        let mut stmt = r
            .conn
            .prepare("SELECT key FROM graph_keys ORDER BY key")
            .unwrap();
        stmt.query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    assert_eq!(
        keys,
        [
            "e:ana",
            "e:ana child",
            "e:ana family",
            "e:ben",
            "e:ben child",
            "e:ben family"
        ]
    );
}

#[test]
fn non_entities_link_nothing_and_relations_are_fixed() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Ana shared a photo of a trail", at(0.0));
    link_as(
        &r,
        a,
        "photo of a woman and a child walking on a trail",
        "thing",
    );
    link_as(&r, a, "family moments", "thing");
    link_as(&r, a, "Ana", "person");
    let shape = r.graph_shape(&tenant()).unwrap();
    assert_eq!((shape.entity_nodes, shape.edges), (1, 1));
    let (relation, label): (String, String) = r
        .conn
        .query_row("SELECT relation, label FROM edges", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .unwrap();
    assert_eq!((relation.as_str(), label.as_str()), ("did", "took part in"));
}

#[test]
fn known_entities_are_those_the_text_names_then_the_most_connected() {
    let r = repo(Ranking::default());
    let a = fact(&r, "Ana's kids like the beach", at(0.0));
    link_as(&r, a, "Ana's kids", "group");
    link_as(&r, a, "Riverside pottery studio", "place");
    let names = |text: &str, limit: usize| -> Vec<String> {
        r.known_entities(&tenant(), text, limit)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect()
    };
    let named = names("Ana: the kids loved the pottery studio", 3);
    assert!(
        named.contains(&"Riverside pottery studio".to_string()),
        "{named:?}"
    );
    assert_eq!(names("anything", 0), Vec::<String>::new());
    // With room left, the most connected others fill it.
    assert_eq!(names("nothing in common", 10).len(), 4);
    // Exact naming, for a fact stored without extraction.
    let exact: Vec<String> = r
        .entities_named_in(&tenant(), "We met at Riverside pottery studio")
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect();
    assert_eq!(exact, ["Riverside pottery studio"]);
}
