//! The fact graph in SQLite: linking a fact to its entities and periods, and
//! the seeds of the graph leg of search (the entities and periods a query
//! mentions). The rules live in `domain::graph`; this is their storage.
//!
//! - An entity or period node is found by its key in `graph_keys`
//!   (`e:<entity key>`, `p:<period>`), never by vector: entity and period
//!   nodes have no vector.
//! - Edges run fact → entity / period, one per (fact, node, relation);
//!   `edges.role` holds the entity type, or `time` for a period.

use crate::domain::graph::{
    PERIOD_KIND, TIME_ROLE, entity_graph_key, entity_key, key_words, node_weight, period_graph_key,
    period_keys, period_label, query_period_patterns,
};
use crate::domain::models::{ENTITY_KIND, TenantId};
use crate::domain::ports::EntityLink;
use crate::domain::ranking::{fts_match_query, stem};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{HashMap, HashSet};

/// The live node a graph key names, if any (a key whose node was deleted
/// reads as absent).
fn node_for_key(conn: &Connection, tenant: &str, key: &str) -> Result<Option<i64>> {
    Ok(conn
        .query_row(
            "SELECT g.node_id FROM graph_keys g JOIN nodes n ON n.id = g.node_id
             WHERE g.tenant_id = ?1 AND g.key = ?2",
            params![tenant, key],
            |r| r.get(0),
        )
        .optional()?)
}

/// The node for `key`, created with `payload` (no vector) when missing.
fn node_for_key_or_create(
    conn: &Connection,
    tenant: &str,
    key: &str,
    payload: &serde_json::Value,
    ccl: &str,
) -> Result<i64> {
    if let Some(id) = node_for_key(conn, tenant, key)? {
        return Ok(id);
    }
    conn.execute(
        "INSERT INTO nodes (tenant_id, payload, status, ccl, is_explicit, support_count, relevance_score)
         VALUES (?1, ?2, 'active', ?3, 0, 1, 1.0)",
        params![tenant, serde_json::to_string(payload)?, ccl],
    )?;
    let id = conn.last_insert_rowid();
    conn.execute(
        "INSERT OR REPLACE INTO graph_keys (tenant_id, key, node_id) VALUES (?1, ?2, ?3)",
        params![tenant, key, id],
    )?;
    Ok(id)
}

/// Add an edge fact → node unless one with this relation exists.
#[allow(clippy::too_many_arguments)]
fn add_edge(
    conn: &Connection,
    fact_id: i64,
    node_id: i64,
    relation: &str,
    role: &str,
    ccl: &str,
    valid_from: Option<&str>,
    valid_until: Option<&str>,
) -> Result<()> {
    use crate::domain::when::normalize_edge_date;
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM edges WHERE source_id = ?1 AND target_id = ?2 AND relation = ?3)",
        params![fact_id, node_id, relation],
        |r| r.get(0),
    )?;
    if exists {
        return Ok(());
    }
    conn.execute(
        "INSERT INTO edges (source_id, target_id, relation, ccl, valid_from, valid_until, weight, role)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1.0, ?7)",
        params![
            fact_id,
            node_id,
            relation,
            ccl,
            valid_from.and_then(|d| normalize_edge_date(d, false)),
            valid_until.and_then(|d| normalize_edge_date(d, true)),
            role
        ],
    )?;
    Ok(())
}

/// Link a fact to the entity `link` names, in one transaction (see
/// [`link_entity_in`]).
pub(super) fn link_entity(
    conn: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    link: &EntityLink,
) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    link_entity_in(&tx, tenant_id, fact_id, link)?;
    tx.commit()?;
    Ok(())
}

/// Link a fact to the entity `link` names: the entity node with the same
/// key (see `domain::graph::entity_key`), created when new. A name with no
/// key (only articles) links nothing. Runs in the caller's transaction.
pub(crate) fn link_entity_in(
    tx: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    link: &EntityLink,
) -> Result<()> {
    let Some(key) = entity_key(&link.name) else {
        return Ok(());
    };
    let payload = serde_json::json!({
        "fact": link.name.trim(),
        "tags": [ENTITY_KIND],
        "kind": ENTITY_KIND,
        "type": link.entity_type,
    });
    let node = node_for_key_or_create(
        tx,
        &tenant_id.0,
        &entity_graph_key(&key),
        &payload,
        &link.ccl,
    )?;
    let relation = if link.relation.trim().is_empty() {
        "mentions"
    } else {
        link.relation.trim()
    };
    add_edge(
        tx,
        fact_id,
        node,
        relation,
        link.entity_type,
        &link.ccl,
        link.valid_from.as_deref(),
        link.valid_until.as_deref(),
    )?;
    Ok(())
}

/// Link a fact to its periods, in one transaction (see [`link_period_in`]).
pub(super) fn link_period(
    conn: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    from: &str,
    to: &str,
    ccl: &str,
) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    link_period_in(&tx, tenant_id, fact_id, from, to, ccl)?;
    tx.commit()?;
    Ok(())
}

/// Link a fact to the periods its date range `from`..`to` (`YYYY-MM-DD`)
/// falls in (see `domain::graph::period_keys`). Runs in the caller's
/// transaction.
pub(crate) fn link_period_in(
    tx: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    from: &str,
    to: &str,
    ccl: &str,
) -> Result<()> {
    for period in period_keys(from, to) {
        let payload = serde_json::json!({
            "fact": period_label(&period),
            "tags": [PERIOD_KIND],
            "kind": PERIOD_KIND,
            "period": period,
        });
        let node =
            node_for_key_or_create(tx, &tenant_id.0, &period_graph_key(&period), &payload, ccl)?;
        add_edge(
            tx,
            fact_id,
            node,
            "during",
            TIME_ROLE,
            ccl,
            Some(from),
            Some(to),
        )?;
    }
    Ok(())
}

/// Entity candidates the keyword index offers for a query, at most this many.
const ENTITY_CANDIDATES: i64 = 200;
/// Seeds kept per query, strongest first.
const MAX_SEEDS: usize = 24;
/// Share of an entity's name words the query must contain.
const MIN_COVERAGE: f64 = 0.5;

fn stems(words: &[String]) -> HashSet<String> {
    words.iter().map(|w| stem(w)).collect()
}

/// The graph leg's seeds for a query: `(node id, weight)`, weight in 0..1.
///
/// - Entities the query names: an entity whose name's words (as compared by
///   `domain::graph::key_words`, then stemmed) are at least half in the
///   query, weighted by that share.
/// - Periods the query names (`domain::graph::query_period_patterns`),
///   weight 1.
/// - The entities of `hit_ids` (top direct hits), weight 0.5.
///
/// Each weight is then scaled by the node's specificity
/// (`domain::graph::node_weight`): a node most facts link to counts little.
pub(super) fn graph_seeds(
    conn: &Connection,
    tenant_id: &TenantId,
    query: &str,
    hit_ids: &[i64],
) -> Result<Vec<(i64, f64)>> {
    let tenant = &tenant_id.0;
    let mut seeds: HashMap<i64, f64> = HashMap::new();
    let mut put = |id: i64, w: f64| {
        let e = seeds.entry(id).or_insert(0.0);
        *e = e.max(w);
    };

    // Entities the query names.
    let query_stems = stems(&key_words(query));
    if let Some(fts) = fts_match_query(query, true) {
        let mut stmt = conn.prepare(
            "SELECT n.id, n.payload FROM fts_nodes f CROSS JOIN nodes n ON n.id = f.rowid
             WHERE fts_nodes MATCH ?1 AND n.tenant_id = ?2 AND n.status = 'active'
               AND json_valid(n.payload) AND json_extract(n.payload, '$.kind') = 'entity'
             LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![fts, tenant, ENTITY_CANDIDATES], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (id, payload) in rows {
            let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
            let name = v["fact"].as_str().unwrap_or("");
            let words = stems(&key_words(name));
            if words.is_empty() {
                continue;
            }
            let coverage = words.intersection(&query_stems).count() as f64 / words.len() as f64;
            if coverage >= MIN_COVERAGE {
                put(id, coverage);
            }
        }
    }

    // Periods the query names.
    let today: String = conn.query_row("SELECT date('now')", [], |r| r.get(0))?;
    for pattern in query_period_patterns(query, &today) {
        let mut stmt = conn.prepare(
            "SELECT g.node_id FROM graph_keys g JOIN nodes n ON n.id = g.node_id
             WHERE g.tenant_id = ?1 AND g.key LIKE ?2",
        )?;
        let ids = stmt
            .query_map(params![tenant, pattern], |r| r.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for id in ids {
            put(id, 1.0);
        }
    }

    // The entities of the top direct hits.
    for hit in hit_ids {
        let mut stmt = conn.prepare(
            "SELECT e.target_id FROM edges e JOIN nodes n ON n.id = e.target_id
             WHERE e.source_id = ?1 AND json_valid(n.payload)
               AND json_extract(n.payload, '$.kind') = 'entity'",
        )?;
        let ids = stmt
            .query_map(params![hit], |r| r.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for id in ids {
            put(id, 0.5);
        }
    }

    if seeds.is_empty() {
        return Ok(Vec::new());
    }
    let total: i64 = conn.query_row(
        "SELECT COUNT(*) FROM nodes WHERE tenant_id = ?1 AND status = 'active'
           AND (CASE WHEN json_valid(payload) THEN json_extract(payload, '$.kind') END) IS NULL",
        params![tenant],
        |r| r.get(0),
    )?;
    let mut out = Vec::with_capacity(seeds.len());
    for (id, w) in seeds {
        let degree: i64 = conn.query_row(
            "SELECT COUNT(DISTINCT source_id) FROM edges WHERE target_id = ?1",
            params![id],
            |r| r.get(0),
        )?;
        let weighted = w * node_weight(degree as usize, total.max(1) as usize);
        if weighted > 0.0 {
            out.push((id, weighted));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(MAX_SEEDS);
    Ok(out)
}
