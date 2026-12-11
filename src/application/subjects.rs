//! `neurolithe link-subjects`: link documents stored before 0.16 (or whose
//! subjects call failed at ingest) to the people, organizations, places and
//! things they are about (see `domain::subjects`).
//!
//! One model call per document, from its stored summary (none for a
//! document without text, which is marked done). A document the
//! model names nothing for is marked done with an empty list; a failed call
//! leaves it unmarked, so a rerun picks it up.

use crate::domain::models::TenantId;
use crate::domain::ports::{ChatModel, MemoryRepository};
use crate::domain::subjects::{select, subjects_input};
use anyhow::Result;

/// What a run did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LinkReport {
    /// Documents that had no subjects yet.
    pub documents: usize,
    /// Documents linked (including those with no subjects found).
    pub linked: usize,
    /// Subject links made.
    pub links: usize,
    /// Model calls made.
    pub model_calls: usize,
    /// Model calls that failed or returned an unusable reply.
    pub failed_calls: usize,
}

/// Link up to `limit` (all when `None`) of `tenant`'s unlinked documents,
/// oldest first.
pub async fn link_subjects(
    repo: &dyn MemoryRepository,
    chat: &dyn ChatModel,
    tenant: &TenantId,
    limit: Option<usize>,
) -> Result<LinkReport> {
    let docs = repo.documents_without_subjects(tenant)?;
    let mut report = LinkReport {
        documents: docs.len(),
        ..Default::default()
    };
    for doc in docs.into_iter().take(limit.unwrap_or(usize::MAX)) {
        let Some(id) = doc.id else { continue };
        let summary = doc
            .payload
            .get("fact")
            .and_then(|f| f.as_str())
            .unwrap_or_default();
        if summary.trim().is_empty() {
            // Nothing to name: done, without a call.
            repo.set_document_subjects(tenant, id, &[])?;
            report.linked += 1;
            continue;
        }
        report.model_calls += 1;
        match chat.document_subjects(&subjects_input(None, summary)).await {
            Ok(drafts) => {
                let subjects = select(&drafts);
                repo.set_document_subjects(tenant, id, &subjects)?;
                report.linked += 1;
                report.links += subjects.len();
            }
            Err(e) => {
                report.failed_calls += 1;
                tracing::warn!("subjects of fact {id} not linked: {e}");
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::models::{CclDefinition, MemoryNode};
    use crate::domain::ports::ExtractedFact;
    use crate::domain::subjects::SubjectDraft;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;
    use async_trait::async_trait;
    use serde_json::json;

    /// Names the bakery in any summary that mentions it, nothing otherwise;
    /// fails on a summary containing "broken".
    struct Namer;

    #[async_trait]
    impl ChatModel for Namer {
        async fn extract_facts(
            &self,
            _d: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            Ok(vec![])
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok(String::new())
        }
        async fn compress_context(&self, m: &str) -> Result<String> {
            Ok(m.into())
        }
        async fn document_subjects(&self, input: &str) -> Result<Vec<SubjectDraft>> {
            anyhow::ensure!(!input.contains("broken"), "bad reply");
            Ok(if input.contains("bakery") {
                vec![SubjectDraft {
                    name: "Sunrise Bakery".into(),
                    kind: Some("organization".into()),
                }]
            } else {
                vec![]
            })
        }
    }

    fn tenant() -> TenantId {
        TenantId("default".into())
    }

    fn store(repo: &SqliteMemoryRepository, fact: &str, data_id: Option<&str>) {
        let mut payload = json!({ "fact": fact });
        if let Some(d) = data_id {
            payload["dataId"] = json!(d);
        }
        repo.store_node(
            &MemoryNode {
                id: None,
                tenant_id: tenant(),
                source_episode_id: None,
                payload,
                status: "archived".into(),
                ccl: "reality".into(),
                is_explicit: true,
                support_count: 1,
                relevance_score: 0.05,
                context_key: None,
            },
            &[1.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
    }

    fn repo() -> SqliteMemoryRepository {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        SqliteMemoryRepository::new(conn)
    }

    #[tokio::test]
    async fn links_documents_once_and_retries_failures() {
        let r = repo();
        store(&r, "Invoice from the bakery", Some("doc_1"));
        store(&r, "A parking ticket", Some("doc_2"));
        store(&r, "A broken scan", Some("doc_3"));
        store(&r, "Ana likes the bakery", None);
        store(&r, "  ", Some("doc_4"));

        let first = link_subjects(&r, &Namer, &tenant(), None).await.unwrap();
        assert_eq!(
            first,
            LinkReport {
                documents: 4,
                linked: 3,
                links: 1,
                model_calls: 3,
                failed_calls: 1,
            }
        );
        let again = link_subjects(&r, &Namer, &tenant(), None).await.unwrap();
        assert_eq!(again.documents, 1, "only the failed one is left");

        let fact = r.find_document_nodes("doc_1").unwrap().remove(0);
        assert_eq!(fact.status, "archived", "status and relevance untouched");
        assert_eq!(fact.payload["subjects"], json!(["Sunrise Bakery"]));
    }

    #[tokio::test]
    async fn limit_caps_the_calls() {
        let r = repo();
        store(&r, "Invoice from the bakery", Some("doc_1"));
        store(&r, "Second bakery invoice", Some("doc_2"));
        let report = link_subjects(&r, &Namer, &tenant(), Some(1)).await.unwrap();
        assert_eq!((report.documents, report.model_calls), (2, 1));
    }
}
