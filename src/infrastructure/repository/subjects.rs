//! Document subjects in SQLite: which document facts still need theirs,
//! and linking a fact to them (see `domain::subjects`).

use super::graph_leg::link_entity_in;
use super::search::{NODE_COLUMNS, row_to_node};
use crate::domain::models::{MemoryNode, TenantId};
use crate::domain::ports::EntityLink;
use crate::domain::subjects::{SUBJECTS_KEY, Subject};
use anyhow::Result;
use rusqlite::{Connection, params};

/// Document facts of the tenant, any status, whose payload has no
/// `subjects` key, oldest first.
pub(super) fn documents_without_subjects(
    conn: &Connection,
    tenant_id: &TenantId,
) -> Result<Vec<MemoryNode>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {NODE_COLUMNS} FROM nodes n
         WHERE n.tenant_id = ?1 AND json_valid(n.payload)
           AND json_extract(n.payload, '$.dataId') IS NOT NULL
           AND json_type(n.payload, '$.{SUBJECTS_KEY}') IS NULL
         ORDER BY n.id"
    ))?;
    let nodes = stmt
        .query_map(params![tenant_id.0], row_to_node)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(nodes)
}

/// Link `fact_id` to each subject (relation `about`, layer of the fact)
/// and set `payload.subjects` to their names, in one transaction. The
/// keyword and vector indexes read the fact's text, which is unchanged.
pub(super) fn set_document_subjects(
    conn: &Connection,
    tenant_id: &TenantId,
    fact_id: i64,
    subjects: &[Subject],
) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    let ccl: String = tx.query_row(
        "SELECT ccl FROM nodes WHERE id = ?1 AND tenant_id = ?2",
        params![fact_id, tenant_id.0],
        |r| r.get(0),
    )?;
    for s in subjects {
        link_entity_in(
            &tx,
            tenant_id,
            fact_id,
            &EntityLink {
                name: s.name.clone(),
                entity_type: s.entity_type,
                relation: "about".into(),
                label: None,
                ccl: ccl.clone(),
                valid_from: None,
                valid_until: None,
            },
        )?;
    }
    let names: Vec<&str> = subjects.iter().map(|s| s.name.as_str()).collect();
    tx.execute(
        &format!("UPDATE nodes SET payload = json_set(payload, '$.{SUBJECTS_KEY}', json(?1)) WHERE id = ?2"),
        params![serde_json::to_string(&names)?, fact_id],
    )?;
    tx.commit()?;
    Ok(())
}
