//! Result reports: poor results from real use, kept as labelled cases.
//!
//! A caller that gets a wrong, missing or stale answer (or finds a document
//! filed under the wrong branch) records what it asked, what came back and
//! what it expected. The reports stay in the workspace's own store, so cases
//! drawn from real data never have to be copied into a shared eval file, and
//! `neurolithe reports check` replays them against the current memory.

use serde::{Deserialize, Serialize};

/// Which tool gave the poor result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportTool {
    QueryMemory,
    RecallLtm,
    /// Where a document was filed in the long-term tree.
    Placement,
}

impl ReportTool {
    pub const NAMES: [&'static str; 3] = ["query_memory", "recall_ltm", "placement"];

    pub fn as_str(self) -> &'static str {
        match self {
            ReportTool::QueryMemory => "query_memory",
            ReportTool::RecallLtm => "recall_ltm",
            ReportTool::Placement => "placement",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "query_memory" => Some(ReportTool::QueryMemory),
            "recall_ltm" => Some(ReportTool::RecallLtm),
            "placement" => Some(ReportTool::Placement),
            _ => None,
        }
    }
}

/// What was wrong with the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportProblem {
    /// A wrong fact or document came back (ranked above the right one).
    Wrong,
    /// The right fact or document did not come back at all.
    Missing,
    /// An out-of-date fact came back instead of the current one.
    Stale,
    /// A document is filed under the wrong branch.
    Misfiled,
}

impl ReportProblem {
    pub const NAMES: [&'static str; 4] = ["wrong", "missing", "stale", "misfiled"];

    pub fn as_str(self) -> &'static str {
        match self {
            ReportProblem::Wrong => "wrong",
            ReportProblem::Missing => "missing",
            ReportProblem::Stale => "stale",
            ReportProblem::Misfiled => "misfiled",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wrong" => Some(ReportProblem::Wrong),
            "missing" => Some(ReportProblem::Missing),
            "stale" => Some(ReportProblem::Stale),
            "misfiled" => Some(ReportProblem::Misfiled),
            _ => None,
        }
    }
}

/// A report as the caller gives it.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct NewReport {
    pub tool: Option<ReportTool>,
    pub problem: Option<ReportProblem>,
    /// The query that gave the poor result (query_memory / recall_ltm).
    pub query: String,
    /// What a good result says: a short phrase a correct hit contains, or a
    /// description of the right document.
    pub expected: String,
    /// The document a correct result returns (recall), or the misfiled
    /// document (placement).
    pub data_id: Option<String>,
    /// The branch path the document belongs under (placement), e.g.
    /// `shopping/dining-out`.
    pub branch: Option<String>,
    /// What came back instead.
    pub got: Option<String>,
    pub note: Option<String>,
}

impl NewReport {
    /// Check the report is complete and checkable; returns it with its text
    /// fields trimmed and empty optionals dropped.
    pub fn validated(mut self) -> Result<(ReportTool, ReportProblem, NewReport), String> {
        let tool = self.tool.ok_or("'tool' is required")?;
        let problem = self.problem.ok_or("'problem' is required")?;
        let clean = |v: Option<String>| {
            v.map(|s| s.trim().to_string())
                .filter(|s: &String| !s.is_empty())
        };
        self.query = self.query.trim().to_string();
        self.expected = self.expected.trim().to_string();
        self.data_id = clean(self.data_id);
        self.branch = clean(self.branch).map(|b| normalize_branch(&b));
        self.got = clean(self.got);
        self.note = clean(self.note);
        match tool {
            ReportTool::Placement => {
                if problem != ReportProblem::Misfiled {
                    return Err("a placement report's problem is 'misfiled'".into());
                }
                if self.data_id.is_none() || self.branch.as_deref().is_none_or(str::is_empty) {
                    return Err(
                        "a placement report needs 'data_id' (the document) and 'branch' \
                         (where it belongs)"
                            .into(),
                    );
                }
            }
            _ => {
                if problem == ReportProblem::Misfiled {
                    return Err("'misfiled' is for placement reports".into());
                }
                if self.query.is_empty() {
                    return Err(
                        "'query' is required for a query_memory or recall_ltm report".into(),
                    );
                }
                if self.expected.is_empty() && self.data_id.is_none() {
                    return Err(
                        "say what should have come back: 'expected' (a short phrase a correct \
                         hit contains) and/or 'data_id' (the right document)"
                            .into(),
                    );
                }
            }
        }
        Ok((tool, problem, self))
    }
}

/// `a / b/`, ` a/b ` → `a/b` (no empty segments, no surrounding spaces).
pub fn normalize_branch(path: &str) -> String {
    path.split('/')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// A stored report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResultReport {
    pub id: i64,
    pub reported_at: String,
    pub tool: ReportTool,
    pub problem: ReportProblem,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub query: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub expected: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub data_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub branch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub got: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    /// `open` or `resolved`.
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub resolved_at: Option<String>,
    /// When `neurolithe reports check` last replayed it, and whether the
    /// expected result came back then.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub checked_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub passed: Option<bool>,
}

/// Whether a hit's text matches a report's `expected` phrase: every word of
/// the phrase occurs in the text (case-insensitive, punctuation ignored).
pub fn text_matches(expected: &str, text: &str) -> bool {
    let words = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    let want = words(expected);
    if want.is_empty() {
        return false;
    }
    let have = words(text);
    want.iter().all(|w| have.contains(w))
}

/// Whether a document filed under `ancestors` (nearest first, as recall
/// reports them, the root last) sits under `branch` (`a/b`).
pub fn under_branch(ancestors: &[String], branch: &str) -> bool {
    let path: Vec<&str> = ancestors
        .iter()
        .rev()
        .map(String::as_str)
        .filter(|n| *n != "root")
        .collect();
    let want: Vec<&str> = branch.split('/').collect();
    !want.is_empty() && path.len() >= want.len() && path[..want.len()] == want[..]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(tool: ReportTool, problem: ReportProblem) -> NewReport {
        NewReport {
            tool: Some(tool),
            problem: Some(problem),
            ..Default::default()
        }
    }

    #[test]
    fn a_recall_report_needs_a_query_and_an_expectation() {
        let r = report(ReportTool::RecallLtm, ReportProblem::Missing);
        assert!(r.clone().validated().unwrap_err().contains("query"));
        let r = NewReport {
            query: " gym membership ".into(),
            ..r
        };
        assert!(r.clone().validated().unwrap_err().contains("expected"));
        let (_, _, ok) = NewReport {
            data_id: Some(" doc_1 ".into()),
            got: Some("  ".into()),
            ..r
        }
        .validated()
        .unwrap();
        assert_eq!(ok.query, "gym membership");
        assert_eq!(ok.data_id.as_deref(), Some("doc_1"));
        assert_eq!(ok.got, None, "a blank field is dropped");
    }

    #[test]
    fn a_placement_report_names_the_document_and_its_branch() {
        let r = report(ReportTool::Placement, ReportProblem::Misfiled);
        assert!(r.clone().validated().is_err());
        let (_, _, ok) = NewReport {
            data_id: Some("doc_7".into()),
            branch: Some(" garden / tools/ ".into()),
            ..r
        }
        .validated()
        .unwrap();
        assert_eq!(ok.branch.as_deref(), Some("garden/tools"));
        assert!(
            report(ReportTool::Placement, ReportProblem::Wrong)
                .validated()
                .is_err()
        );
        let wrong = NewReport {
            query: "q".into(),
            expected: "x".into(),
            ..report(ReportTool::QueryMemory, ReportProblem::Misfiled)
        };
        assert!(wrong.validated().is_err());
    }

    #[test]
    fn text_matches_every_word_of_the_phrase() {
        assert!(text_matches(
            "Lia, violin",
            "Lia started violin lessons in May."
        ));
        assert!(!text_matches("Lia violin", "Lia started cello lessons."));
        assert!(!text_matches("", "anything"));
    }

    #[test]
    fn under_branch_reads_the_path_from_the_root() {
        let anc = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = anc(&["tools", "garden", "root"]);
        assert!(under_branch(&a, "garden"));
        assert!(under_branch(&a, "garden/tools"));
        assert!(!under_branch(&a, "tools"));
        assert!(!under_branch(&a, "garden/seeds"));
        assert!(!under_branch(&anc(&["root"]), "garden"));
    }
}
