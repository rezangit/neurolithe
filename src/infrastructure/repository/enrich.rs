//! The backfill of fact questions (`neurolithe enrich`; see
//! `application::enrich`): which facts still lack them, the turn each came
//! from, and writing a fact's questions with its new vector.

use super::search::{NODE_COLUMNS, row_to_node};
use super::vector_index::{index_if_eligible, unindex};
use crate::domain::models::{Episode, MemoryNode, SessionId, TenantId};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};

/// Active plain facts of `tenant_id` with no `questions` yet, oldest first.
/// Entities, working-memory turns, subjects and document facts (`kind` or
/// `dataId` set) are not facts a question is asked about and are left out.
pub(super) fn facts_without_questions(
    conn: &Connection,
    tenant_id: &TenantId,
) -> Result<Vec<MemoryNode>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {NODE_COLUMNS} FROM nodes n
         WHERE n.tenant_id = ?1 AND n.status = 'active' AND json_valid(n.payload)
           AND json_extract(n.payload, '$.kind') IS NULL
           AND json_extract(n.payload, '$.dataId') IS NULL
           AND json_extract(n.payload, '$.questions') IS NULL
         ORDER BY n.id"
    ))?;
    let nodes = stmt
        .query_map(params![tenant_id.0], row_to_node)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(nodes)
}

/// One stored dialogue turn.
pub(super) fn get_episode(conn: &Connection, episode_id: i64) -> Result<Option<Episode>> {
    Ok(conn
        .query_row(
            "SELECT id, tenant_id, session_id, raw_dialogue, ccl, created_at, occurred_at
             FROM episodes WHERE id = ?1",
            params![episode_id],
            |r| {
                Ok(Episode {
                    id: Some(r.get(0)?),
                    tenant_id: TenantId(r.get(1)?),
                    session_id: SessionId(r.get(2)?),
                    raw_dialogue: r.get(3)?,
                    ccl: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                    created_at: r.get(5)?,
                    occurred_at: r.get(6)?,
                })
            },
        )
        .optional()?)
}

/// Replace a node's payload and vector, as one change, without touching its
/// support or relevance: adding search keys is not a use of the fact.
pub(super) fn set_search_key(
    conn: &Connection,
    node_id: i64,
    payload: &serde_json::Value,
    embedding: &[f32],
) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    let status: String = tx.query_row(
        "SELECT status FROM nodes WHERE id = ?1",
        params![node_id],
        |r| r.get(0),
    )?;
    tx.execute(
        "UPDATE nodes SET payload = ?1 WHERE id = ?2",
        params![serde_json::to_string(payload)?, node_id],
    )?;
    unindex(&tx, node_id)?;
    index_if_eligible(&tx, node_id, &status, embedding)?;
    tx.commit()?;
    Ok(())
}
