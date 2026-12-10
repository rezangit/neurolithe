//! Result reports from real use: record them (`report_result`), list them,
//! and replay them against the current memory (`neurolithe reports check`).
//!
//! A replay runs the reported query the way the tool runs it (a
//! `query_memory` replay reinforces what it returns, like any read) or, for
//! a misfiled document, looks up where the document is filed now. It passes
//! when the expected result is in the top `k`.

use std::sync::Arc;

use anyhow::Result;
use serde::Serialize;

use crate::application::introspection::IntrospectionService;
use crate::application::query_service::{QueryRequest, QueryScope, QueryService};
use crate::domain::ltm::{LtmRepository, TreeNodeKind};
use crate::domain::models::WORKSPACE_TENANT;
use crate::domain::reports::{NewReport, ReportTool, ResultReport, text_matches, under_branch};

/// How deep a replay looks by default: each tool's own default breadth
/// (`query_memory` 30 facts, `recall_ltm` 10 documents).
pub const QUERY_MEMORY_CHECK_K: usize = 30;
pub const RECALL_CHECK_K: usize = 10;

/// What `report_result` returns.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AddedReport {
    pub id: i64,
    /// Open reports in this workspace, this one included.
    pub open_reports: usize,
}

/// One report replayed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckResult {
    pub id: i64,
    pub tool: ReportTool,
    pub passed: bool,
    /// Rank (1-based) of the first matching hit, when one came back.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<usize>,
    /// For a misfiled document: where it is filed now (`a/b`), or why it
    /// could not be checked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Records and replays one workspace's result reports.
#[derive(Clone)]
pub struct ReportService {
    ltm: Arc<dyn LtmRepository>,
}

impl ReportService {
    pub fn new(ltm: Arc<dyn LtmRepository>) -> Self {
        Self { ltm }
    }

    /// Validate and store a report.
    pub fn add(&self, report: NewReport) -> Result<AddedReport> {
        let (tool, problem, report) = report.validated().map_err(anyhow::Error::msg)?;
        let id = self.ltm.add_report(tool, problem, &report)?;
        let (open, _) = self.ltm.report_counts()?;
        Ok(AddedReport {
            id,
            open_reports: open,
        })
    }

    pub fn list(&self, open_only: bool, limit: usize, offset: usize) -> Result<Vec<ResultReport>> {
        self.ltm.reports(open_only, limit, offset)
    }

    /// `(open, resolved)`.
    pub fn counts(&self) -> Result<(usize, usize)> {
        self.ltm.report_counts()
    }

    pub fn resolve(&self, id: i64) -> Result<bool> {
        self.ltm.resolve_report(id)
    }

    /// Replay `reports` and record each outcome on its report.
    pub async fn check(
        &self,
        reports: &[ResultReport],
        query: &QueryService,
        introspection: &IntrospectionService,
        k: Option<usize>,
    ) -> Result<Vec<CheckResult>> {
        let mut out = Vec::with_capacity(reports.len());
        for report in reports {
            let result = match report.tool {
                ReportTool::Placement => check_placement(report, introspection)?,
                ReportTool::RecallLtm => {
                    let req = QueryRequest::new(
                        QueryScope::Ltm,
                        WORKSPACE_TENANT.to_string(),
                        report.query.clone(),
                        k.unwrap_or(RECALL_CHECK_K),
                    );
                    let hits = query.execute(&req).await?.ltm;
                    // Documents only: a concept hit is not an answer.
                    let rank = hits
                        .iter()
                        .filter(|h| h.entry.kind == TreeNodeKind::Leaf)
                        .position(|h| {
                            let text = format!(
                                "{}\n{}\n{}",
                                h.entry.name,
                                h.entry.summary,
                                h.passage.as_deref().unwrap_or("")
                            );
                            matches(report, h.leaves.iter().map(|l| l.data_id.as_str()), &text)
                        });
                    found(report, rank)
                }
                ReportTool::QueryMemory => {
                    let req = QueryRequest::new(
                        QueryScope::Stm,
                        WORKSPACE_TENANT.to_string(),
                        report.query.clone(),
                        k.unwrap_or(QUERY_MEMORY_CHECK_K),
                    );
                    let hits = query.execute(&req).await?.stm;
                    let rank = hits
                        .iter()
                        .position(|h| matches(report, h.data_id.as_deref(), &h.fact));
                    found(report, rank)
                }
            };
            self.ltm.record_report_check(report.id, result.passed)?;
            out.push(result);
        }
        Ok(out)
    }
}

/// A hit matches when it is the expected document, or (with no expected
/// document) when its text holds every word of the expected phrase.
fn matches<'a>(
    report: &ResultReport,
    data_ids: impl IntoIterator<Item = &'a str>,
    text: &str,
) -> bool {
    match &report.data_id {
        Some(want) => data_ids.into_iter().any(|id| id == want),
        None => text_matches(&report.expected, text),
    }
}

fn found(report: &ResultReport, rank: Option<usize>) -> CheckResult {
    CheckResult {
        id: report.id,
        tool: report.tool,
        passed: rank.is_some(),
        rank: rank.map(|r| r + 1),
        detail: None,
    }
}

fn check_placement(
    report: &ResultReport,
    introspection: &IntrospectionService,
) -> Result<CheckResult> {
    let (data_id, branch) = match (&report.data_id, &report.branch) {
        (Some(d), Some(b)) => (d, b),
        _ => {
            return Ok(CheckResult {
                id: report.id,
                tool: report.tool,
                passed: false,
                rank: None,
                detail: Some("no data_id or branch on the report".into()),
            });
        }
    };
    let trace = introspection.trace_data_id(data_id)?;
    if trace.ltm_leaf.is_none() {
        return Ok(CheckResult {
            id: report.id,
            tool: report.tool,
            passed: false,
            rank: None,
            detail: Some("document not in the archive".into()),
        });
    }
    let ancestors: Vec<String> = trace.ltm_branch.iter().map(|n| n.name.clone()).collect();
    let now = ancestors
        .iter()
        .rev()
        .filter(|n| *n != "root")
        .cloned()
        .collect::<Vec<_>>()
        .join("/");
    Ok(CheckResult {
        id: report.id,
        tool: report.tool,
        passed: under_branch(&ancestors, branch),
        rank: None,
        detail: Some(if now.is_empty() {
            "filed under root".into()
        } else {
            format!("filed under {now}")
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::ltm_retrieval::LtmRetrieval;
    use crate::application::retrieval::RetrievalService;
    use crate::domain::ltm::{DocumentBody, Provenance, TreeEdge, TreeNode};
    use crate::domain::models::{MemoryNode, REALITY_CCL, TenantId};
    use crate::domain::ports::{Embedder, MemoryRepository};
    use crate::domain::reports::{ReportProblem, ReportTool};
    use crate::domain::thresholds::{ThresholdOverrides, Thresholds};
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::ltm_repository::SqliteLtmRepository;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::{init_ltm_schema, init_schema};

    const DIM: usize = 4;

    struct FixedEmbedder;

    #[async_trait::async_trait]
    impl Embedder for FixedEmbedder {
        async fn embed_text(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }
    }

    struct World {
        reports: ReportService,
        query: QueryService,
        introspection: IntrospectionService,
        ltm: Arc<dyn LtmRepository>,
    }

    /// root → garden → tools, root → kitchen; a spade receipt misfiled
    /// under kitchen; one STM fact about violin lessons.
    fn world() -> World {
        let stm_conn = init_db(None as Option<&String>).unwrap();
        init_schema(&stm_conn, DIM).unwrap();
        let stm = Arc::new(SqliteMemoryRepository::new(stm_conn));
        stm.store_node(
            &MemoryNode {
                id: None,
                tenant_id: TenantId(WORKSPACE_TENANT.into()),
                source_episode_id: None,
                payload: serde_json::json!({ "fact": "Lia started violin lessons in May." }),
                status: "active".into(),
                ccl: REALITY_CCL.into(),
                is_explicit: true,
                support_count: 1,
                relevance_score: 1.0,
                context_key: None,
            },
            &[1.0, 0.0, 0.0, 0.0],
        )
        .unwrap();

        let ltm_conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&ltm_conn, DIM).unwrap();
        let repo = Arc::new(SqliteLtmRepository::new(ltm_conn));
        let node = |name: &str, kind| repo.create_node(&TreeNode::new(name, name, kind), None);
        let root = node("root", TreeNodeKind::Spine).unwrap();
        let garden = node("garden", TreeNodeKind::Spine).unwrap();
        let tools = node("tools", TreeNodeKind::Spine).unwrap();
        let kitchen = node("kitchen", TreeNodeKind::Spine).unwrap();
        for (p, c) in [(root, garden), (garden, tools), (root, kitchen)] {
            repo.add_edge(&TreeEdge::new(p, c)).unwrap();
        }
        repo.create_leaf_node(
            &TreeNode::new("Spade receipt", "A garden spade, 24.00", TreeNodeKind::Leaf),
            &[1.0, 0.0, 0.0, 0.0],
            "doc_spade",
            &Provenance {
                source: "test".into(),
                ingested_at: None,
                confidence: 1.0,
            },
            kitchen,
            Some(&DocumentBody {
                title: "Spade receipt".into(),
                text: "Receipt: one garden spade, 24.00".into(),
            }),
        )
        .unwrap();

        let ltm: Arc<dyn LtmRepository> = repo;
        let embedder: Arc<dyn Embedder> = Arc::new(FixedEmbedder);
        let (thresholds, _) =
            Thresholds::resolve("local:bge-small-en-v1.5", ThresholdOverrides::default()).unwrap();
        World {
            reports: ReportService::new(ltm.clone()),
            query: QueryService::new(
                RetrievalService::new(embedder.clone(), stm.clone() as Arc<dyn MemoryRepository>),
                LtmRetrieval::new(ltm.clone()),
                embedder,
            ),
            introspection: IntrospectionService::new(stm, ltm.clone(), thresholds),
            ltm,
        }
    }

    fn report(tool: ReportTool, problem: ReportProblem) -> NewReport {
        NewReport {
            tool: Some(tool),
            problem: Some(problem),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn replays_each_kind_of_report_against_the_current_memory() {
        let w = world();
        let add = |r: NewReport| w.reports.add(r).unwrap().id;
        let found_doc = add(NewReport {
            query: "spade".into(),
            data_id: Some("doc_spade".into()),
            ..report(ReportTool::RecallLtm, ReportProblem::Missing)
        });
        let absent_doc = add(NewReport {
            query: "spade".into(),
            data_id: Some("doc_rake".into()),
            ..report(ReportTool::RecallLtm, ReportProblem::Missing)
        });
        let fact = add(NewReport {
            query: "what does Lia play".into(),
            expected: "Lia violin".into(),
            ..report(ReportTool::QueryMemory, ReportProblem::Missing)
        });
        let wrong_fact = add(NewReport {
            query: "what does Lia play".into(),
            expected: "Lia cello".into(),
            ..report(ReportTool::QueryMemory, ReportProblem::Wrong)
        });
        let misfiled = add(NewReport {
            data_id: Some("doc_spade".into()),
            branch: Some("garden/tools".into()),
            ..report(ReportTool::Placement, ReportProblem::Misfiled)
        });
        let filed_right = add(NewReport {
            data_id: Some("doc_spade".into()),
            branch: Some("kitchen".into()),
            ..report(ReportTool::Placement, ReportProblem::Misfiled)
        });
        let gone = add(NewReport {
            data_id: Some("doc_gone".into()),
            branch: Some("garden".into()),
            ..report(ReportTool::Placement, ReportProblem::Misfiled)
        });

        let mut listed = w.reports.list(false, 100, 0).unwrap();
        listed.reverse();
        let results = w
            .reports
            .check(&listed, &w.query, &w.introspection, None)
            .await
            .unwrap();
        let by_id = |id: i64| results.iter().find(|r| r.id == id).unwrap().clone();

        assert!(by_id(found_doc).passed);
        assert_eq!(by_id(found_doc).rank, Some(1));
        assert!(!by_id(absent_doc).passed);
        assert!(by_id(fact).passed, "{:?}", by_id(fact));
        assert!(!by_id(wrong_fact).passed);
        let m = by_id(misfiled);
        assert!(!m.passed);
        assert_eq!(m.detail.as_deref(), Some("filed under kitchen"));
        assert!(by_id(filed_right).passed);
        assert_eq!(
            by_id(gone).detail.as_deref(),
            Some("document not in the archive")
        );

        // Each outcome is recorded on its report.
        for r in w.reports.list(false, 100, 0).unwrap() {
            assert!(r.checked_at.is_some(), "{r:?}");
            assert_eq!(r.passed, Some(by_id(r.id).passed), "{r:?}");
        }
    }

    #[test]
    fn reports_are_listed_newest_first_resolved_and_survive_a_reset() {
        let w = world();
        let first = w
            .reports
            .add(NewReport {
                query: "spade".into(),
                expected: "spade".into(),
                got: Some("a pie recipe".into()),
                ..report(ReportTool::RecallLtm, ReportProblem::Wrong)
            })
            .unwrap();
        assert_eq!(first.open_reports, 1);
        let second = w
            .reports
            .add(NewReport {
                data_id: Some("doc_spade".into()),
                branch: Some("garden".into()),
                ..report(ReportTool::Placement, ReportProblem::Misfiled)
            })
            .unwrap();
        assert_eq!(second.open_reports, 2);

        let listed = w.reports.list(false, 10, 0).unwrap();
        assert_eq!(
            listed.iter().map(|r| r.id).collect::<Vec<_>>(),
            [second.id, first.id]
        );
        assert_eq!(listed[1].got.as_deref(), Some("a pie recipe"));
        assert_eq!(listed[1].status, "open");

        assert!(w.reports.resolve(first.id).unwrap());
        assert!(!w.reports.resolve(9999).unwrap());
        assert_eq!(w.reports.counts().unwrap(), (1, 1));
        let open = w.reports.list(true, 10, 0).unwrap();
        assert_eq!(open.iter().map(|r| r.id).collect::<Vec<_>>(), [second.id]);
        let resolved = &w.reports.list(false, 10, 0).unwrap()[1];
        assert_eq!(resolved.status, "resolved");
        assert!(resolved.resolved_at.is_some());

        // Reports are labels, not derived data: a reset keeps them.
        w.ltm.reset_store().unwrap();
        assert_eq!(w.reports.counts().unwrap(), (1, 1));
        assert_eq!(w.reports.list(false, 1, 1).unwrap()[0].id, first.id);
    }

    #[test]
    fn an_incomplete_report_is_refused() {
        let w = world();
        let err = w
            .reports
            .add(report(ReportTool::RecallLtm, ReportProblem::Missing))
            .unwrap_err();
        assert!(err.to_string().contains("query"), "{err}");
        assert_eq!(w.reports.counts().unwrap(), (0, 0));
    }
}
