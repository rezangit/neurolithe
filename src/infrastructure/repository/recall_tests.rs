//! Recall quality: dialogue turns are searchable, entity anchors are never
//! hits, and a distance cutoff can say "nothing relevant".

use super::*;
use crate::domain::models::{ENTITY_KIND, Episode, RecallOptions, SOURCE_DIALOGUE, SessionId};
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

fn reality() -> Vec<String> {
    vec!["reality".to_string()]
}

fn turn(repo: &SqliteMemoryRepository, session: &str, text: &str, at: &str) -> i64 {
    repo.store_episode(&Episode {
        id: None,
        tenant_id: tenant(),
        session_id: SessionId(session.into()),
        raw_dialogue: text.into(),
        ccl: "reality".into(),
        created_at: None,
        occurred_at: Some(at.into()),
    })
    .unwrap()
}

fn node(repo: &SqliteMemoryRepository, payload: serde_json::Value, v: [f32; 4]) -> i64 {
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
    .unwrap()
}

fn search(
    repo: &SqliteMemoryRepository,
    q: &str,
    v: [f32; 4],
    tf: &TimeFilter,
    opts: &RecallOptions,
) -> Vec<MemoryResult> {
    repo.search_episodes(q, &v, &tenant(), tf, &reality(), 10, opts)
        .unwrap()
}

/// Issue 2: a dialogue turn is found by its (stemmed) words and, once
/// indexed, by meaning; hits carry their source and date, and the time
/// filter reads the date the turn was said.
#[test]
fn dialogue_turns_are_searchable() {
    let repo = repo();
    let painted = turn(&repo, "s", "Ana: I painted a lake sunrise", "2023-05-08");
    let museum = turn(&repo, "s", "Ben: we went to the museum", "2023-06-01");
    repo.index_episode(museum, &[0.0, 1.0, 0.0, 0.0]).unwrap();

    let none = RecallOptions::default();
    let by_word = search(
        &repo,
        "painting",
        [1.0, 0.0, 0.0, 0.0],
        &TimeFilter::default(),
        &none,
    );
    assert_eq!(by_word[0].fact, "Ana: I painted a lake sunrise");
    assert_eq!(by_word[0].source.as_deref(), Some(SOURCE_DIALOGUE));
    assert_eq!(by_word[0].occurred_at.as_deref(), Some("2023-05-08"));

    let by_meaning = search(
        &repo,
        "gallery",
        [0.0, 1.0, 0.0, 0.0],
        &TimeFilter::default(),
        &none,
    );
    assert_eq!(by_meaning.len(), 1);
    assert_eq!(by_meaning[0].fact, "Ben: we went to the museum");

    let june = TimeFilter {
        after: Some("2023-05-15".into()),
        before: None,
    };
    let filtered = search(&repo, "painting museum", [0.0, 1.0, 0.0, 0.0], &june, &none);
    assert_eq!(filtered.len(), 1, "{filtered:?}");
    assert_eq!(filtered[0].fact, "Ben: we went to the museum");
    let _ = painted;
}

/// The extractor's context: earlier turns of the same session only, oldest
/// first, at most `limit`.
#[test]
fn recent_episodes_are_the_sessions_previous_turns() {
    let repo = repo();
    turn(&repo, "s", "one", "2023-01-01");
    turn(&repo, "other", "elsewhere", "2023-01-01");
    turn(&repo, "s", "two", "2023-01-02");
    turn(&repo, "s", "three", "2023-01-03");
    let four = turn(&repo, "s", "four", "2023-01-04");
    let ctx = repo
        .recent_episodes(&tenant(), &SessionId("s".into()), four, 2)
        .unwrap();
    let texts: Vec<_> = ctx.iter().map(|e| e.raw_dialogue.as_str()).collect();
    assert_eq!(texts, ["two", "three"]);
    assert!(
        repo.recent_episodes(&tenant(), &SessionId("s".into()), four, 0)
            .unwrap()
            .is_empty()
    );
}

/// Issue 3: entity anchors are never search hits (by word or vector), but
/// still show up as their facts' connections.
#[test]
fn entities_are_connections_not_hits() {
    let repo = repo();
    let fact = node(
        &repo,
        json!({"fact": "Ana adopted a dog named Rex"}),
        [1.0, 0.0, 0.0, 0.0],
    );
    let rex = node(
        &repo,
        json!({"fact": "Rex", "tags": [ENTITY_KIND], "kind": ENTITY_KIND}),
        [1.0, 0.0, 0.0, 0.0],
    );
    repo.store_edge(&Edge {
        source_id: fact,
        target_id: rex,
        relation: "owns".into(),
        ccl: "reality".into(),
        valid_from: None,
        valid_until: None,
        weight: 1.0,
    })
    .unwrap();

    let hits = repo
        .query_with_graph(
            "Rex",
            &[1.0, 0.0, 0.0, 0.0],
            &tenant(),
            &TimeFilter::default(),
            &reality(),
            10,
        )
        .unwrap();
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].fact, "Ana adopted a dog named Rex");
    assert!(hits[0].connections.iter().any(|c| c.entity == "Rex"));
}

/// Issue 7: `max_distance` drops far hits (an empty answer means nothing
/// relevant), and hits report their distance.
#[test]
fn distance_cutoff_and_report() {
    let repo = repo();
    node(&repo, json!({"fact": "near fact"}), [1.0, 0.0, 0.0, 0.0]);
    node(&repo, json!({"fact": "far fact"}), [0.0, 1.0, 0.0, 0.0]);
    let q = [1.0, 0.0, 0.0, 0.0];
    let query = |opts: &RecallOptions| {
        repo.query_facts(
            "fact",
            &q,
            &tenant(),
            &TimeFilter::default(),
            &reality(),
            10,
            opts,
        )
        .unwrap()
    };

    let all = query(&RecallOptions {
        max_distance: None,
        with_distance: true,
        ..Default::default()
    });
    assert_eq!(all.len(), 2);
    let far = all.iter().find(|m| m.fact == "far fact").unwrap();
    assert!(
        (far.distance.unwrap() - 2f64.sqrt()).abs() < 1e-4,
        "{far:?}"
    );

    let near = query(&RecallOptions {
        max_distance: Some(0.5),
        with_distance: true,
        ..Default::default()
    });
    assert_eq!(near.len(), 1);
    assert_eq!(near[0].fact, "near fact");
    assert!(near[0].distance.unwrap() < 1e-4);

    // Without the options, results look exactly as before.
    let plain = query(&RecallOptions::default());
    assert!(
        plain
            .iter()
            .all(|m| m.distance.is_none() && m.source.is_none())
    );

    // Nothing within reach: empty.
    let nothing = repo
        .query_facts(
            "zebra",
            &[0.0, 0.0, 1.0, 0.0],
            &tenant(),
            &TimeFilter::default(),
            &reality(),
            10,
            &RecallOptions {
                max_distance: Some(0.5),
                with_distance: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(nothing.is_empty(), "{nothing:?}");

    // Dialogue hits obey the cutoff too.
    let id = turn(&repo, "s", "far away turn", "2023-01-01");
    repo.index_episode(id, &[0.0, 0.0, 0.0, 1.0]).unwrap();
    let opts = RecallOptions {
        max_distance: Some(0.5),
        with_distance: true,
        ..Default::default()
    };
    assert!(search(&repo, "turn", q, &TimeFilter::default(), &opts).is_empty());
}

/// A fact taken from `turn`.
fn turn_fact(repo: &SqliteMemoryRepository, turn: i64, fact: &str, v: [f32; 4]) -> i64 {
    repo.store_node(
        &MemoryNode {
            id: None,
            tenant_id: tenant(),
            source_episode_id: Some(turn),
            payload: json!({ "fact": fact }),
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

fn facts(
    repo: &SqliteMemoryRepository,
    q: &str,
    v: [f32; 4],
    k: usize,
    opts: &RecallOptions,
) -> Vec<String> {
    repo.query_facts(
        q,
        &v,
        &tenant(),
        &TimeFilter::default(),
        &reality(),
        k,
        opts,
    )
    .unwrap()
    .into_iter()
    .map(|r| r.fact)
    .collect()
}

/// Three facts from one turn outrank a fact from another turn; with a cap
/// of one fact per turn, the other turn's fact takes the second slot, and
/// with more slots than eligible facts the capped ones fill the rest.
#[test]
fn the_turn_cap_makes_room_for_other_turns() {
    use crate::domain::selection::Selection;
    let repo = repo();
    let a = turn(&repo, "s", "Ana: the zoo trip", "2026-01-01");
    let b = turn(&repo, "s", "Ana: the lake trip", "2026-02-01");
    turn_fact(&repo, a, "Ana went to the zoo trip", [1.0, 0.0, 0.0, 0.0]);
    turn_fact(
        &repo,
        a,
        "Ana saw lions on the zoo trip",
        [0.98, 0.2, 0.0, 0.0],
    );
    turn_fact(
        &repo,
        a,
        "Ana fed goats on the zoo trip",
        [0.97, 0.24, 0.0, 0.0],
    );
    turn_fact(
        &repo,
        b,
        "Ana kayaked on the lake trip",
        [0.7, 0.0, 0.7, 0.0],
    );
    let q = [1.0, 0.0, 0.0, 0.0];
    let plain = RecallOptions {
        graph: Some(false),
        selection: Some(Selection::off()),
        ..Default::default()
    };
    let off = facts(&repo, "trip", q, 2, &plain);
    assert!(off.iter().all(|f| f.contains("zoo")), "{off:?}");
    // The default: one fact per turn.
    let capped = RecallOptions {
        graph: Some(false),
        ..Default::default()
    };
    let on = facts(&repo, "trip", q, 2, &capped);
    assert_eq!(on.len(), 2);
    assert!(on[0].contains("zoo") && on[1].contains("lake"), "{on:?}");
    assert_eq!(facts(&repo, "trip", q, 4, &capped).len(), 4);
}
