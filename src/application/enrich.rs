//! `neurolithe enrich`: give facts stored before extraction wrote questions
//! the questions they answer (see `domain::fact_key`).
//!
//! Facts are grouped by the dialogue turn they were taken from, so one model
//! call writes the questions of all of a turn's facts with the turn and the
//! turns before it in view (a reply then carries the question it replied
//! to). Facts with no source turn (`store_memory`, or a turn since deleted)
//! go [`BATCH`] to a call, by their text alone. Each fact gets its questions
//! and a new vector in one change; its support and relevance are left alone.
//! A failed call skips its facts (logged), so a rerun picks them up.

use crate::domain::extraction::{questions_input, today_utc};
use crate::domain::fact_key;
use crate::domain::models::{MemoryNode, TenantId};
use crate::domain::ports::{ChatModel, Embedder, MemoryRepository};
use anyhow::Result;
use std::collections::BTreeMap;

/// Facts without a source turn sent to one model call.
pub const BATCH: usize = 20;

/// What a run did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EnrichReport {
    /// Facts that had no questions.
    pub facts: usize,
    /// Facts that got questions.
    pub enriched: usize,
    /// Model calls made.
    pub model_calls: usize,
    /// Model calls that failed or returned an unusable reply.
    pub failed_calls: usize,
}

/// Backfill the questions of every active plain fact of `tenant` that has
/// none. `context_turns`: earlier turns of the session shown with a fact's
/// turn (as at extraction).
pub async fn enrich_facts(
    repo: &dyn MemoryRepository,
    embedder: &dyn Embedder,
    chat: &dyn ChatModel,
    tenant: &TenantId,
    context_turns: usize,
) -> Result<EnrichReport> {
    let facts = repo.facts_without_questions(tenant)?;
    let mut report = EnrichReport {
        facts: facts.len(),
        ..Default::default()
    };

    let mut by_turn: BTreeMap<i64, Vec<MemoryNode>> = BTreeMap::new();
    let mut loose: Vec<MemoryNode> = Vec::new();
    for fact in facts {
        match fact.source_episode_id {
            Some(ep) => by_turn.entry(ep).or_default().push(fact),
            None => loose.push(fact),
        }
    }

    for (episode_id, group) in by_turn {
        let Some(turn) = repo.get_episode(episode_id)? else {
            loose.extend(group);
            continue;
        };
        let context = match turn.id {
            Some(id) => repo.recent_episodes(tenant, &turn.session_id, id, context_turns)?,
            None => Vec::new(),
        };
        let said_at = turn
            .occurred_at
            .clone()
            .or_else(|| turn.created_at.clone())
            .unwrap_or_else(today_utc);
        let texts: Vec<String> = group.iter().map(fact_text).collect();
        let input = questions_input(Some((&turn.raw_dialogue, &said_at, &context)), &texts);
        enrich_group(repo, embedder, chat, &group, &input, &mut report).await?;
    }
    for group in loose.chunks(BATCH) {
        let texts: Vec<String> = group.iter().map(fact_text).collect();
        let input = questions_input(None, &texts);
        enrich_group(repo, embedder, chat, group, &input, &mut report).await?;
    }
    Ok(report)
}

fn fact_text(node: &MemoryNode) -> String {
    node.payload
        .get("fact")
        .and_then(|f| f.as_str())
        .unwrap_or_default()
        .to_string()
}

/// One model call for `group`; store what it returns. A failed call, or a
/// reply with the wrong number of lists, skips the group.
async fn enrich_group(
    repo: &dyn MemoryRepository,
    embedder: &dyn Embedder,
    chat: &dyn ChatModel,
    group: &[MemoryNode],
    input: &str,
    report: &mut EnrichReport,
) -> Result<()> {
    report.model_calls += 1;
    let lists = match chat.fact_questions(input).await {
        Ok(lists) if lists.len() == group.len() => lists,
        Ok(lists) => {
            report.failed_calls += 1;
            tracing::warn!(
                "enrich: {} question list(s) for {} fact(s); skipped",
                lists.len(),
                group.len()
            );
            return Ok(());
        }
        Err(e) => {
            report.failed_calls += 1;
            tracing::warn!(
                "enrich: model call failed, {} fact(s) skipped: {e}",
                group.len()
            );
            return Ok(());
        }
    };
    for (node, raw) in group.iter().zip(lists) {
        let questions = fact_key::clean_questions(raw);
        let (Some(id), false) = (node.id, questions.is_empty()) else {
            continue;
        };
        let mut payload = node.payload.clone();
        payload[fact_key::QUESTIONS_KEY] = serde_json::json!(questions);
        let embedding = embedder
            .embed_text(&fact_key::payload_search_text(&payload))
            .await?;
        repo.set_search_key(id, &payload, &embedding)?;
        report.enriched += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::models::{CclDefinition, Episode, SessionId};
    use crate::domain::ports::ExtractedFact;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;
    use async_trait::async_trait;
    use std::sync::Mutex;

    /// Writes "Q<n> about <fact>?" for each numbered fact; records inputs.
    struct Writer {
        inputs: Mutex<Vec<String>>,
        fail_on: Option<&'static str>,
    }

    #[async_trait]
    impl ChatModel for Writer {
        async fn extract_facts(&self, _: &str, _: &[CclDefinition]) -> Result<Vec<ExtractedFact>> {
            Ok(vec![])
        }
        async fn generate_ccl_description(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        async fn compress_context(&self, _: &str) -> Result<String> {
            Ok(String::new())
        }
        async fn fact_questions(&self, input: &str) -> Result<Vec<Vec<String>>> {
            self.inputs.lock().unwrap().push(input.to_string());
            if self.fail_on.is_some_and(|f| input.contains(f)) {
                anyhow::bail!("down");
            }
            let facts = input
                .split(crate::domain::extraction::FACTS_HEADING)
                .nth(1)
                .unwrap_or_default();
            Ok(facts
                .lines()
                .filter_map(|l| l.split_once(". "))
                .map(|(_, f)| vec![format!("What about {f}?")])
                .collect())
        }
    }

    struct Fixed;
    #[async_trait]
    impl Embedder for Fixed {
        async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
            Ok(vec![text.len() as f32, 1.0, 0.0, 0.0])
        }
    }

    fn tenant() -> TenantId {
        TenantId("t".into())
    }

    fn node(payload: serde_json::Value, episode: Option<i64>) -> MemoryNode {
        MemoryNode {
            id: None,
            tenant_id: tenant(),
            source_episode_id: episode,
            payload,
            status: "active".into(),
            ccl: "reality".into(),
            is_explicit: episode.is_none(),
            support_count: 1,
            relevance_score: 0.4,
            context_key: None,
        }
    }

    fn turn(text: &str) -> Episode {
        Episode {
            id: None,
            tenant_id: tenant(),
            session_id: SessionId("s".into()),
            raw_dialogue: text.into(),
            ccl: "reality".into(),
            created_at: None,
            occurred_at: Some("2023-07-17".into()),
        }
    }

    #[tokio::test]
    async fn backfills_facts_with_their_turn_and_leaves_the_rest() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let repo = SqliteMemoryRepository::new(conn);
        let q = repo
            .store_episode(&turn("Melanie: Any fun plans for the summer?"))
            .unwrap();
        let a = repo
            .store_episode(&turn("Caroline: Researching adoption agencies!"))
            .unwrap();
        let e = [1.0, 0.0, 0.0, 0.0];
        let from_turn = repo
            .store_node(
                &node(
                    serde_json::json!({"fact": "Caroline is researching adoption agencies."}),
                    Some(a),
                ),
                &e,
            )
            .unwrap();
        let explicit = repo
            .store_node(
                &node(serde_json::json!({"fact": "Ana likes tea."}), None),
                &e,
            )
            .unwrap();
        // Not backfilled: already enriched, an entity, a document fact.
        repo.store_node(
            &node(serde_json::json!({"fact": "x", "questions": ["q?"]}), None),
            &e,
        )
        .unwrap();
        repo.store_node(
            &node(
                serde_json::json!({"fact": "Caroline", "kind": "entity"}),
                Some(q),
            ),
            &e,
        )
        .unwrap();
        repo.store_node(
            &node(serde_json::json!({"fact": "doc", "dataId": "doc_1"}), None),
            &e,
        )
        .unwrap();

        let chat = Writer {
            inputs: Mutex::new(vec![]),
            fail_on: None,
        };
        let report = enrich_facts(&repo, &Fixed, &chat, &tenant(), 4)
            .await
            .unwrap();
        assert_eq!(
            report,
            EnrichReport {
                facts: 2,
                enriched: 2,
                model_calls: 2,
                failed_calls: 0
            }
        );
        let inputs = chat.inputs.lock().unwrap();
        // The turn's call sees the question it replied to.
        assert!(
            inputs[0].contains("Melanie: Any fun plans for the summer?"),
            "{}",
            inputs[0]
        );
        assert!(inputs[0].contains("Message date: 2023-07-17"));

        let facts = repo.facts_without_questions(&tenant()).unwrap();
        assert!(facts.is_empty(), "{facts:?}");
        let export: serde_json::Value =
            serde_json::from_str(&repo.export_tenant(&tenant()).unwrap()).unwrap();
        let caroline = export["extracted_facts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["fact"] == "Caroline is researching adoption agencies.")
            .unwrap();
        assert_eq!(
            caroline["questions"],
            serde_json::json!(["What about Caroline is researching adoption agencies.?"])
        );
        // Support and relevance untouched.
        let ana = repo
            .list_node_summaries(10, 0, None, Some("Ana likes tea"))
            .unwrap();
        assert_eq!(ana[0].support_count, 1);
        assert!((ana[0].relevance_score - 0.4).abs() < 1e-9);
        // Searchable by the question's words through the keyword leg.
        let hits = repo
            .hybrid_search("What about Ana", &[0.0, 0.0, 0.0, 1.0], &tenant(), 5)
            .unwrap();
        assert!(
            hits.iter().any(|h| h.payload["fact"] == "Ana likes tea."),
            "{hits:?}"
        );
        let _ = (from_turn, explicit);
    }

    #[tokio::test]
    async fn a_failed_call_skips_its_facts_for_a_rerun() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let repo = SqliteMemoryRepository::new(conn);
        let e = [1.0, 0.0, 0.0, 0.0];
        repo.store_node(
            &node(serde_json::json!({"fact": "Ana likes tea."}), None),
            &e,
        )
        .unwrap();
        let chat = Writer {
            inputs: Mutex::new(vec![]),
            fail_on: Some("tea"),
        };
        let report = enrich_facts(&repo, &Fixed, &chat, &tenant(), 4)
            .await
            .unwrap();
        assert_eq!((report.enriched, report.failed_calls), (0, 1));
        assert_eq!(repo.facts_without_questions(&tenant()).unwrap().len(), 1);
    }
}
