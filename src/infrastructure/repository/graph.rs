//! Writes to the memory graph: episodes, nodes (with their KNN vector), edges,
//! support/content updates, and the read reinforcement that resets decay.

use super::vector_index::{index_if_eligible, unindex};
use crate::domain::models::{Edge, Episode, MemoryNode, SessionId, TenantId};
use anyhow::Result;
use rusqlite::{Connection, params};

pub(super) fn store_episode(conn: &Connection, episode: &Episode) -> Result<i64> {
    conn.execute(
        "INSERT INTO episodes (tenant_id, session_id, raw_dialogue, ccl, occurred_at)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            episode.tenant_id.0,
            episode.session_id.0,
            episode.raw_dialogue,
            episode.ccl,
            episode.occurred_at
        ],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Index an episode's vector in `vec_episodes` (replacing any earlier one).
/// An empty or all-zero vector is not indexed.
pub(super) fn index_episode(conn: &Connection, episode_id: i64, embedding: &[f32]) -> Result<()> {
    if !embedding.iter().any(|x| *x != 0.0) {
        return Ok(());
    }
    let tx = conn.unchecked_transaction()?;
    tx.execute(
        "DELETE FROM vec_episodes WHERE node_id = ?1",
        params![episode_id],
    )?;
    tx.execute(
        "INSERT INTO vec_episodes(node_id, embedding) VALUES (?1, ?2)",
        params![
            episode_id,
            crate::infrastructure::embedding_codec::as_blob(embedding)
        ],
    )?;
    tx.commit()?;
    Ok(())
}

/// The `limit` episodes of one session stored before `before_id`, oldest
/// first.
pub(super) fn recent_episodes(
    conn: &Connection,
    tenant_id: &TenantId,
    session_id: &SessionId,
    before_id: i64,
    limit: usize,
) -> Result<Vec<Episode>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare(
        "SELECT id, raw_dialogue, ccl, created_at, occurred_at FROM episodes
         WHERE tenant_id = ?1 AND session_id = ?2 AND id < ?3
         ORDER BY id DESC LIMIT ?4",
    )?;
    let mut episodes = stmt
        .query_map(
            params![tenant_id.0, session_id.0, before_id, limit as i64],
            |r| {
                Ok(Episode {
                    id: Some(r.get(0)?),
                    tenant_id: tenant_id.clone(),
                    session_id: session_id.clone(),
                    raw_dialogue: r.get(1)?,
                    ccl: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    created_at: r.get(3)?,
                    occurred_at: r.get(4)?,
                })
            },
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    episodes.reverse();
    Ok(episodes)
}

pub(super) fn store_node(conn: &Connection, node: &MemoryNode, embedding: &[f32]) -> Result<i64> {
    let payload_json = serde_json::to_string(&node.payload)?;

    let tx = conn.unchecked_transaction()?;

    tx.execute(
        "INSERT INTO nodes (tenant_id, source_episode_id, payload, status, ccl, is_explicit, support_count, relevance_score, context_key)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            node.tenant_id.0,
            node.source_episode_id,
            payload_json,
            node.status,
            node.ccl,
            node.is_explicit,
            node.support_count,
            node.relevance_score,
            node.context_key
        ],
    )?;
    let node_id = tx.last_insert_rowid();
    index_if_eligible(&tx, node_id, &node.status, embedding)?;

    tx.commit()?;
    Ok(node_id)
}

/// SQL predicate (on `nodes`, `?1` = the dataId) for a document's own facts:
/// they carry the `dataId` and no graph `kind`, so the `subject` anchors and
/// turns that merely refer to the document are never matched.
pub(super) const DOCUMENT_FACT: &str =
    "json_extract(payload, '$.dataId') = ?1 AND json_extract(payload, '$.kind') IS NULL";

/// Upsert a document fact in one transaction: drop every existing document
/// fact for `data_id` (edges and vectors first), then insert `node`.
pub(super) fn replace_document_node(
    conn: &Connection,
    data_id: &str,
    node: &MemoryNode,
    embedding: &[f32],
) -> Result<i64> {
    let tx = conn.unchecked_transaction()?;
    let old = format!("SELECT id FROM nodes WHERE {DOCUMENT_FACT}");
    tx.execute(
        &format!("DELETE FROM edges WHERE source_id IN ({old}) OR target_id IN ({old})"),
        params![data_id],
    )?;
    tx.execute(
        &format!("DELETE FROM vec_nodes WHERE node_id IN ({old})"),
        params![data_id],
    )?;
    tx.execute(
        &format!("DELETE FROM nodes WHERE {DOCUMENT_FACT}"),
        params![data_id],
    )?;
    let node_id = insert_node(&tx, node)?;
    index_if_eligible(&tx, node_id, &node.status, embedding)?;
    tx.commit()?;
    Ok(node_id)
}

/// Hydrate one document's fact (see `MemoryRepository::hydrate_document`):
/// reinforce it if active, revive it if archived, or store `fallback` when
/// the document has no fact. One transaction.
pub(super) fn hydrate_document(
    conn: &Connection,
    data_id: &str,
    fallback: &MemoryNode,
    embedding: &[f32],
) -> Result<crate::domain::ports::Hydrated> {
    use crate::domain::ports::Hydrated;
    let tx = conn.unchecked_transaction()?;
    let facts: Vec<(i64, String)> = tx
        .prepare(&format!(
            "SELECT id, status FROM nodes WHERE {DOCUMENT_FACT} ORDER BY id"
        ))?
        .query_map(params![data_id], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;

    let outcome = if facts.is_empty() {
        let node_id = insert_node(&tx, fallback)?;
        index_if_eligible(&tx, node_id, &fallback.status, embedding)?;
        Hydrated::Created
    } else {
        let revived = facts.iter().any(|(_, status)| status != "active");
        for (id, _) in &facts {
            // Restart the decay clock like a read does (`boost_relevance`),
            // and make the fact searchable again: archiving dropped its
            // vector, so it is restored from the leaf's.
            tx.execute(
                "UPDATE nodes SET status = 'active', relevance_score = 1.0,
                     last_accessed_at = CURRENT_TIMESTAMP, last_decayed_at = CURRENT_TIMESTAMP
                 WHERE id = ?1",
                params![id],
            )?;
            unindex(&tx, *id)?;
            index_if_eligible(&tx, *id, "active", embedding)?;
        }
        if revived {
            Hydrated::Revived
        } else {
            Hydrated::Refreshed
        }
    };
    tx.commit()?;
    Ok(outcome)
}

fn insert_node(conn: &Connection, node: &MemoryNode) -> Result<i64> {
    conn.execute(
        "INSERT INTO nodes (tenant_id, source_episode_id, payload, status, ccl, is_explicit, support_count, relevance_score, context_key)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            node.tenant_id.0,
            node.source_episode_id,
            serde_json::to_string(&node.payload)?,
            node.status,
            node.ccl,
            node.is_explicit,
            node.support_count,
            node.relevance_score,
            node.context_key
        ],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Store an edge. Its dates are normalised to `YYYY-MM-DD` text (see
/// [`normalize_edge_date`]); one that is not a date is dropped.
///
/// [`normalize_edge_date`]: crate::domain::when::normalize_edge_date
pub(super) fn store_edge(conn: &Connection, edge: &Edge) -> Result<()> {
    use crate::domain::when::normalize_edge_date;
    let valid_from = edge
        .valid_from
        .as_deref()
        .and_then(|d| normalize_edge_date(d, false));
    let valid_until = edge
        .valid_until
        .as_deref()
        .and_then(|d| normalize_edge_date(d, true));
    conn.execute(
        "INSERT INTO edges (source_id, target_id, relation, ccl, valid_from, valid_until, weight) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            edge.source_id,
            edge.target_id,
            edge.relation,
            edge.ccl,
            valid_from,
            valid_until,
            edge.weight
        ],
    )?;
    Ok(())
}

pub(super) fn boost_relevance(conn: &Connection, node_ids: &[i64]) -> Result<()> {
    let placeholders: Vec<String> = (1..=node_ids.len()).map(|i| format!("?{i}")).collect();
    // A read reinforces: score back to 1.0, and the decay clock restarts
    // (last_decayed_at = now) so an actively-used note stays hot — decay
    // measures inactivity, not wall-clock age.
    let query = format!(
        "UPDATE nodes SET relevance_score = 1.0, last_accessed_at = CURRENT_TIMESTAMP, last_decayed_at = CURRENT_TIMESTAMP WHERE id IN ({})",
        placeholders.join(", ")
    );
    conn.execute(&query, rusqlite::params_from_iter(node_ids))?;
    Ok(())
}

pub(super) fn update_node_support(
    conn: &Connection,
    node_id: i64,
    new_payload: Option<&serde_json::Value>,
) -> Result<()> {
    if let Some(payload) = new_payload {
        let payload_json = serde_json::to_string(payload)?;
        conn.execute(
            "UPDATE nodes SET support_count = support_count + 1, relevance_score = 1.0, updated_at = CURRENT_TIMESTAMP, payload = ?1 WHERE id = ?2",
            params![payload_json, node_id],
        )?;
    } else {
        conn.execute(
            "UPDATE nodes SET support_count = support_count + 1, relevance_score = 1.0, updated_at = CURRENT_TIMESTAMP WHERE id = ?1",
            params![node_id],
        )?;
    }
    Ok(())
}

pub(super) fn update_node_content(
    conn: &Connection,
    node_id: i64,
    payload: &serde_json::Value,
    embedding: &[f32],
) -> Result<()> {
    let payload_json = serde_json::to_string(payload)?;
    let tx = conn.unchecked_transaction()?;
    let status: String = tx.query_row(
        "SELECT status FROM nodes WHERE id = ?1",
        params![node_id],
        |r| r.get(0),
    )?;
    tx.execute(
        "UPDATE nodes SET support_count = support_count + 1, relevance_score = 1.0, updated_at = CURRENT_TIMESTAMP, payload = ?1 WHERE id = ?2",
        params![payload_json, node_id],
    )?;
    // The text changed, so the vector must follow it — a stale embedding
    // would keep matching the *old* meaning (ARC-2/DEV-10).
    unindex(&tx, node_id)?;
    index_if_eligible(&tx, node_id, &status, embedding)?;
    tx.commit()?;
    Ok(())
}
