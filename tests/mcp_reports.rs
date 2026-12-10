//! ROADMAP item 8: poor results from real use, recorded with `report_result`,
//! listed by `inspect` view `reports`, replayed by `neurolithe reports check`.
mod common;

use common::Harness;
use serde_json::json;

#[test]
fn report_result_records_listable_cases_that_the_cli_replays() {
    let mut h = Harness::start();
    let filed = h.call(
        "remember_document",
        json!({"title": "Spade receipt", "text": "Garden centre receipt: one garden spade, 24.00."}),
    );
    filed.assert_ok();
    let data_id = filed.json()["data_id"].as_str().unwrap().to_string();

    let recall = h.call(
        "report_result",
        json!({
            "tool": "recall_ltm",
            "problem": "missing",
            "query": "garden spade receipt",
            "data_id": data_id,
            "got": "a pie recipe"
        }),
    );
    recall.assert_ok();
    assert_eq!(recall.json()["open_reports"], 1, "{}", recall.text);

    let placement = h.call(
        "report_result",
        json!({
            "tool": "placement",
            "problem": "misfiled",
            "data_id": data_id,
            "branch": "garden / tools"
        }),
    );
    placement.assert_ok();
    assert_eq!(placement.json()["open_reports"], 2);

    let view = h.call("inspect", json!({"view": "reports"}));
    view.assert_ok();
    let listed = view.json();
    assert_eq!(listed["open"], 2, "{listed}");
    assert_eq!(listed["resolved"], 0);
    let reports = listed["reports"].as_array().unwrap();
    assert_eq!(reports[0]["tool"], "placement", "newest first: {listed}");
    assert_eq!(reports[0]["branch"], "garden/tools");
    assert_eq!(reports[1]["got"], "a pie recipe");
    assert_eq!(reports[1]["status"], "open");

    // An argument of another view is refused, as for every view.
    assert!(
        h.call("inspect", json!({"view": "reports", "data_id": "x"}))
            .is_error
    );

    // The CLI replays them beside the running server: the document is found
    // (the fake embedder is deterministic), and it is not under garden/tools.
    let check = h.home.cli(&["reports", "check"]);
    assert_eq!(check.code, Some(1), "{}\n{}", check.stdout, check.stderr);
    assert!(check.stdout.contains("PASS recall_ltm"), "{}", check.stdout);
    assert!(check.stdout.contains("FAIL placement"), "{}", check.stdout);
    assert!(check.stdout.contains("1 of 2 report(s) pass."));

    let resolve = h.home.cli(&["reports", "resolve", "1"]);
    resolve.assert_success();
    let json_list = h.home.cli(&["reports", "list", "--json"]);
    json_list.assert_success();
    let all = json_list.json();
    assert_eq!(all[1]["status"], "resolved", "{all}");
    assert_eq!(all[1]["passed"], true, "check recorded the outcome: {all}");
    assert_eq!(all[0]["passed"], false);

    let added = h.home.cli(&[
        "reports",
        "add",
        "--tool",
        "query_memory",
        "--problem",
        "stale",
        "--query",
        "where does Ana live",
        "--expected",
        "Ana Lisbon",
    ]);
    added.assert_success();
    assert!(
        added.stdout.contains("Recorded report #3 (2 open)"),
        "{}",
        added.stdout
    );
    let open = h.home.cli(&["reports", "list", "--open"]);
    open.assert_success();
    assert!(
        open.stdout.starts_with("2 open, 1 resolved"),
        "{}",
        open.stdout
    );
}

#[test]
fn an_incomplete_or_unknown_report_is_a_caller_error() {
    let mut h = Harness::start();
    for args in [
        json!({"tool": "recall_ltm", "problem": "missing"}),
        json!({"tool": "recall_ltm", "problem": "missing", "query": "x"}),
        json!({"tool": "query_memory", "problem": "misfiled", "query": "x", "expected": "y"}),
        json!({"tool": "placement", "problem": "misfiled", "data_id": "doc_1"}),
        json!({"tool": "search", "problem": "wrong", "query": "x", "expected": "y"}),
        json!({"tool": "recall_ltm", "problem": "slow", "query": "x", "expected": "y"}),
    ] {
        let res = h.call("report_result", args.clone());
        assert!(res.is_error, "{args} was accepted: {}", res.text);
    }
    let view = h.call("inspect", json!({"view": "reports"}));
    assert_eq!(view.json()["open"], 0);
}
