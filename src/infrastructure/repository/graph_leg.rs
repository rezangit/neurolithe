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
    GROUP_ROLE, MEMBER_OF, PERIOD_KIND, TIME_ROLE, canonical_relation, entity_graph_key,
    entity_key, group_parent, is_entity_name, key_words, node_weight, period_graph_key,
    period_keys, period_label, query_period_patterns,
};
use crate::domain::models::{ENTITY_KIND, TenantId};
use crate::domain::ports::{EntityLink, GraphShape, KnownEntity};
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

/// An edge to add: what it links and how.
struct NewEdge<'a> {
    source: i64,
    target: i64,
    relation: &'a str,
    /// The extractor's own wording, when it differs from `relation`.
    label: Option<&'a str>,
    role: &'a str,
    ccl: &'a str,
    valid_from: Option<&'a str>,
    valid_until: Option<&'a str>,
}

/// Add an edge unless one with this source, target and relation exists.
fn add_edge(conn: &Connection, e: NewEdge<'_>) -> Result<()> {
    let NewEdge {
        source: fact_id,
        target: node_id,
        relation,
        label,
        role,
        ccl,
        valid_from,
        valid_until,
    } = e;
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
        "INSERT INTO edges (source_id, target_id, relation, ccl, valid_from, valid_until, weight, role, label)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1.0, ?7, ?8)",
        params![
            fact_id,
            node_id,
            relation,
            ccl,
            valid_from.and_then(|d| normalize_edge_date(d, false)),
            valid_until.and_then(|d| normalize_edge_date(d, true)),
            role,
            label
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
/// key (see `domain::graph::entity_key`), created when new, and that node
/// to the wider group it belongs to (`domain::graph::group_parent`). A name
/// that is not an entity (`domain::graph::is_entity_name`: a picture
/// description, an abstract phrase) links nothing. The relation is stored
/// as one of `domain::graph::RELATIONS`, the extractor's wording as the
/// edge's label. Runs in the caller's transaction.
pub(crate) fn link_entity_in(
    tx: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    link: &EntityLink,
) -> Result<()> {
    if !is_entity_name(&link.name) {
        return Ok(());
    }
    let Some(node) = entity_node(
        tx,
        &tenant_id.0,
        link.name.trim(),
        link.entity_type,
        &link.ccl,
    )?
    else {
        return Ok(());
    };
    let raw = link.relation.trim();
    let relation = if raw.is_empty() {
        "about"
    } else {
        canonical_relation(raw)
    };
    let label = link
        .label
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .or_else(|| {
            (!raw.is_empty() && raw.to_lowercase().replace([' ', '-'], "_") != relation)
                .then_some(raw)
        });
    add_edge(
        tx,
        NewEdge {
            source: fact_id,
            target: node,
            relation,
            label,
            role: link.entity_type,
            ccl: &link.ccl,
            valid_from: link.valid_from.as_deref(),
            valid_until: link.valid_until.as_deref(),
        },
    )?;
    Ok(())
}

/// Deepest chain of group links followed from one entity.
const MAX_GROUP_DEPTH: usize = 3;

/// The entity node named `name` (by key), created when new; a new or found
/// owned group is linked to its wider group, up to [`MAX_GROUP_DEPTH`]
/// levels. `None` for a name with no key.
pub(crate) fn entity_node(
    tx: &Connection,
    tenant: &str,
    name: &str,
    entity_type: &str,
    ccl: &str,
) -> Result<Option<i64>> {
    let Some(key) = entity_key(name) else {
        return Ok(None);
    };
    let payload = serde_json::json!({
        "fact": name,
        "tags": [ENTITY_KIND],
        "kind": ENTITY_KIND,
        "type": entity_type,
    });
    let node = node_for_key_or_create(tx, tenant, &entity_graph_key(&key), &payload, ccl)?;
    let (mut child, mut child_name) = (node, name.to_string());
    for _ in 0..MAX_GROUP_DEPTH {
        let Some((parent_name, parent_type, role)) = group_parent(&child_name) else {
            break;
        };
        let Some(parent_key) = entity_key(&parent_name) else {
            break;
        };
        let parent_payload = serde_json::json!({
            "fact": parent_name,
            "tags": [ENTITY_KIND],
            "kind": ENTITY_KIND,
            "type": parent_type,
        });
        let parent = node_for_key_or_create(
            tx,
            tenant,
            &entity_graph_key(&parent_key),
            &parent_payload,
            ccl,
        )?;
        if parent == child {
            break;
        }
        add_edge(
            tx,
            NewEdge {
                source: child,
                target: parent,
                relation: MEMBER_OF,
                label: None,
                role,
                ccl,
                valid_from: None,
                valid_until: None,
            },
        )?;
        if role != GROUP_ROLE {
            break;
        }
        (child, child_name) = (parent, parent_name);
    }
    Ok(Some(node))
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
            NewEdge {
                source: fact_id,
                target: node,
                relation: "during",
                label: None,
                role: TIME_ROLE,
                ccl,
                valid_from: Some(from),
                valid_until: Some(to),
            },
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

/// Share of a group's seed weight its members get ("Ana's family" →
/// "Ana's kids"), and a member's its group.
const GROUP_DOWN: f64 = 0.8;
const GROUP_UP: f64 = 0.5;

/// Spread seed weight across group edges (`domain::graph::GROUP_ROLE`): a
/// query about a family also reaches facts about its members, and, more
/// weakly, one about the kids reaches the family. Owner edges are not
/// crossed. Each node keeps its strongest weight.
fn expand_groups(conn: &Connection, seeds: &mut HashMap<i64, f64>) -> Result<()> {
    let mut frontier: Vec<(i64, f64)> = seeds.iter().map(|(k, v)| (*k, *v)).collect();
    let mut down =
        conn.prepare("SELECT source_id FROM edges WHERE target_id = ?1 AND role = ?2")?;
    let mut up = conn.prepare("SELECT target_id FROM edges WHERE source_id = ?1 AND role = ?2")?;
    for _ in 0..MAX_GROUP_DEPTH {
        let mut next = Vec::new();
        for (id, w) in &frontier {
            let members = down
                .query_map(params![id, GROUP_ROLE], |r| r.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let groups = up
                .query_map(params![id, GROUP_ROLE], |r| r.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for (other, f) in members
                .into_iter()
                .map(|m| (m, GROUP_DOWN))
                .chain(groups.into_iter().map(|g| (g, GROUP_UP)))
            {
                let nw = w * f;
                let cur = seeds.entry(other).or_insert(0.0);
                if nw > *cur + 1e-9 {
                    *cur = nw;
                    next.push((other, nw));
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    Ok(())
}

/// Entities the query names: an entity whose name's words (as compared by
/// `domain::graph::key_words`, then stemmed) are at least half in the
/// query, with that share.
fn named_entities(conn: &Connection, tenant: &str, query: &str) -> Result<Vec<(i64, f64)>> {
    let mut out = Vec::new();
    let query_stems = stems(&key_words(query));
    let Some(fts) = fts_match_query(query, true) else {
        return Ok(out);
    };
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
            out.push((id, coverage));
        }
    }
    Ok(out)
}

/// The subjects of the category leg (see `domain::category`): the entities
/// the query names and, for a group ("Lena's family"), its members, down
/// group edges only (a question about Theo is not about his whole family).
/// Sorted ids; empty when the query names nothing.
pub(super) fn category_subjects(
    conn: &Connection,
    tenant_id: &TenantId,
    query: &str,
) -> Result<Vec<i64>> {
    let mut subjects: HashSet<i64> = named_entities(conn, &tenant_id.0, query)?
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let mut frontier: Vec<i64> = subjects.iter().copied().collect();
    // Membership edges only: a fact's link to a group carries the same role.
    let mut down = conn.prepare(
        "SELECT source_id FROM edges WHERE target_id = ?1 AND role = ?2 AND relation = ?3",
    )?;
    for _ in 0..MAX_GROUP_DEPTH {
        let mut next = Vec::new();
        for id in &frontier {
            for m in down
                .query_map(params![id, GROUP_ROLE, MEMBER_OF], |r| r.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
            {
                if subjects.insert(m) {
                    next.push(m);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    let mut out: Vec<i64> = subjects.into_iter().collect();
    out.sort_unstable();
    Ok(out)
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
    for (id, coverage) in named_entities(conn, tenant, query)? {
        put(id, coverage);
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
    expand_groups(conn, &mut seeds)?;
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

/// Entity nodes whose name words the `text` covers by at least
/// `min_coverage` (stemmed, see [`graph_seeds`]), best covered first, then
/// most connected.
fn entities_covered(
    conn: &Connection,
    tenant: &str,
    text: &str,
    min_coverage: f64,
) -> Result<Vec<(KnownEntity, i64)>> {
    let Some(fts) = fts_match_query(text, true) else {
        return Ok(Vec::new());
    };
    let text_stems = stems(&key_words(text));
    let mut stmt = conn.prepare(
        "SELECT n.id, n.payload,
                (SELECT COUNT(*) FROM edges e WHERE e.target_id = n.id OR e.source_id = n.id)
         FROM fts_nodes f CROSS JOIN nodes n ON n.id = f.rowid
         WHERE fts_nodes MATCH ?1 AND n.tenant_id = ?2 AND n.status = 'active'
           AND json_valid(n.payload) AND json_extract(n.payload, '$.kind') = 'entity'
         LIMIT ?3",
    )?;
    let rows = stmt
        .query_map(params![fts, tenant, ENTITY_CANDIDATES], |r| {
            Ok((r.get::<_, String>(1)?, r.get::<_, i64>(2)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut out = Vec::new();
    for (payload, degree) in rows {
        let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
        let name = v["fact"].as_str().unwrap_or("").to_string();
        let words = stems(&key_words(&name));
        if words.is_empty() {
            continue;
        }
        let coverage = words.intersection(&text_stems).count() as f64 / words.len() as f64;
        if coverage + 1e-9 >= min_coverage {
            let entity_type = v["type"].as_str().unwrap_or("thing").to_string();
            out.push((KnownEntity { name, entity_type }, coverage, degree));
        }
    }
    out.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(b.2.cmp(&a.2))
            .then(a.0.name.cmp(&b.0.name))
    });
    Ok(out.into_iter().map(|(e, _, d)| (e, d)).collect())
}

/// See `MemoryRepository::known_entities`.
pub(super) fn known_entities(
    conn: &Connection,
    tenant_id: &TenantId,
    text: &str,
    limit: usize,
) -> Result<Vec<KnownEntity>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut out: Vec<KnownEntity> = entities_covered(conn, &tenant_id.0, text, MIN_COVERAGE)?
        .into_iter()
        .map(|(e, _)| e)
        .take(limit)
        .collect();
    if out.len() < limit {
        let mut stmt = conn.prepare(
            "SELECT n.payload FROM nodes n
             WHERE n.tenant_id = ?1 AND n.status = 'active' AND json_valid(n.payload)
               AND json_extract(n.payload, '$.kind') = 'entity'
             ORDER BY (SELECT COUNT(*) FROM edges e WHERE e.target_id = n.id) DESC, n.id
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![tenant_id.0, limit as i64], |r| {
                r.get::<_, String>(0)
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for payload in rows {
            if out.len() >= limit {
                break;
            }
            let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
            let name = v["fact"].as_str().unwrap_or("").to_string();
            if name.is_empty() || out.iter().any(|e| e.name == name) {
                continue;
            }
            let entity_type = v["type"].as_str().unwrap_or("thing").to_string();
            out.push(KnownEntity { name, entity_type });
        }
    }
    Ok(out)
}

/// See `MemoryRepository::entities_named_in`.
pub(super) fn entities_named_in(
    conn: &Connection,
    tenant_id: &TenantId,
    text: &str,
) -> Result<Vec<KnownEntity>> {
    Ok(entities_covered(conn, &tenant_id.0, text, 1.0)?
        .into_iter()
        .map(|(e, _)| e)
        .collect())
}

/// See `MemoryRepository::graph_shape`.
pub(super) fn graph_shape(conn: &Connection, tenant_id: &TenantId) -> Result<GraphShape> {
    let t = &tenant_id.0;
    let count = |sql: &str| -> Result<usize> {
        Ok(conn.query_row(sql, params![t], |r| r.get::<_, i64>(0))? as usize)
    };
    let mut per_entity = conn.prepare(
        "SELECT COUNT(DISTINCT e.source_id) FROM nodes n JOIN edges e ON e.target_id = n.id
         JOIN nodes f ON f.id = e.source_id
         WHERE n.tenant_id = ?1 AND json_valid(n.payload)
           AND json_extract(n.payload, '$.kind') = 'entity'
           AND IFNULL(json_extract(f.payload, '$.kind'), '') = ''
         GROUP BY n.id ORDER BY 1 DESC",
    )?;
    let facts_per_entity = per_entity
        .query_map(params![t], |r| r.get::<_, i64>(0).map(|c| c as usize))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut fact_links = conn.prepare(
        "SELECT f.id, (CASE WHEN json_valid(n.payload) AND json_extract(n.payload, '$.kind') = 'entity'
                       THEN json_extract(n.payload, '$.fact') END)
         FROM nodes f LEFT JOIN edges e ON e.source_id = f.id LEFT JOIN nodes n ON n.id = e.target_id
         WHERE f.tenant_id = ?1 AND f.status = 'active' AND json_valid(f.payload)
           AND json_extract(f.payload, '$.kind') IS NULL
           AND json_extract(f.payload, '$.dataId') IS NULL
         ORDER BY f.id",
    )?;
    let mut fact_entities: Vec<Vec<String>> = Vec::new();
    let mut last: Option<i64> = None;
    for row in fact_links.query_map(params![t], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?))
    })? {
        let (id, name) = row?;
        if last != Some(id) {
            fact_entities.push(Vec::new());
            last = Some(id);
        }
        if let (Some(name), Some(names)) = (name, fact_entities.last_mut())
            && !names.contains(&name)
        {
            names.push(name);
        }
    }
    Ok(GraphShape {
        facts_per_entity,
        fact_entities,
        entity_nodes: count(
            "SELECT COUNT(*) FROM nodes WHERE tenant_id = ?1 AND json_valid(payload)
               AND json_extract(payload, '$.kind') = 'entity'",
        )?,
        period_nodes: count(
            "SELECT COUNT(*) FROM nodes WHERE tenant_id = ?1 AND json_valid(payload)
               AND json_extract(payload, '$.kind') = 'period'",
        )?,
        edges: count(
            "SELECT COUNT(*) FROM edges e JOIN nodes n ON n.id = e.source_id WHERE n.tenant_id = ?1",
        )?,
        single_edge_entities: count(
            "SELECT COUNT(*) FROM nodes n WHERE n.tenant_id = ?1 AND json_valid(n.payload)
               AND json_extract(n.payload, '$.kind') = 'entity'
               AND (SELECT COUNT(*) FROM edges e WHERE e.target_id = n.id OR e.source_id = n.id) = 1",
        )?,
        relation_names: count(
            "SELECT COUNT(DISTINCT e.relation) FROM edges e JOIN nodes n ON n.id = e.source_id
             WHERE n.tenant_id = ?1",
        )?,
        group_edges: count(&format!(
            "SELECT COUNT(*) FROM edges e JOIN nodes n ON n.id = e.source_id
             WHERE n.tenant_id = ?1 AND e.role = '{GROUP_ROLE}'"
        ))?,
    })
}
