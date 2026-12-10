//! Store metadata and schema migrations (Phase 2 §4).
//!
//! Every store (STM and LTM, per workspace) carries:
//! - `PRAGMA user_version`: the schema version, advanced by an ordered list of
//!   migrations (0 → current). A legacy store with no `meta` table is v0.
//! - A `meta(key, value)` table: `schema_version`, `store_kind` (`stm`|`ltm`),
//!   `created_at`, and the embedding identity (`embedding_provider`,
//!   `embedding_model`, `embedding_dim`) that produced its vectors.
//!
//! [`prepare_store`] is the single entry point used whenever a store is opened.
//! It refuses stores that are newer than this binary, of the wrong kind, or
//! embedded by a different model/dimension (pointing at `neurolithe reembed`).
//! Before migrating an existing store it takes an automatic `VACUUM INTO` backup.

use crate::domain::models::WORKSPACE_TENANT;
use crate::domain::ports::EmbeddingIdentity;
use crate::infrastructure::schema::{
    LTM_VEC_TABLES, STM_VEC_TABLES, create_ltm_doc_bodies, create_ltm_reports,
    create_ltm_vec_tables, create_stm_data_id_index, create_stm_edge_indexes, create_stm_vec_table,
    drop_vec_tables, init_ltm_schema, init_schema, vec_table_dim,
};
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use std::path::{Path, PathBuf};

/// Which of a workspace's two stores a database file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    Stm,
    Ltm,
}

impl StoreKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            StoreKind::Stm => "stm",
            StoreKind::Ltm => "ltm",
        }
    }

    /// The schema version this binary brings the store to.
    pub fn latest_version(&self) -> i64 {
        self.migrations().len() as i64
    }

    fn migrations(&self) -> &'static [Migration] {
        match self {
            StoreKind::Stm => STM_MIGRATIONS,
            StoreKind::Ltm => LTM_MIGRATIONS,
        }
    }

    pub(crate) fn vec_tables(&self) -> &'static [&'static str] {
        match self {
            StoreKind::Stm => STM_VEC_TABLES,
            StoreKind::Ltm => LTM_VEC_TABLES,
        }
    }

    /// (a table only this kind has, a table only the other kind has) — to
    /// recognise a legacy store that predates `meta.store_kind`.
    fn signature_tables(&self) -> (&'static str, &'static str) {
        match self {
            StoreKind::Stm => ("nodes", "tree_nodes"),
            StoreKind::Ltm => ("tree_nodes", "nodes"),
        }
    }

    pub(crate) fn create_vec_tables(&self, conn: &Connection, dim: usize) -> rusqlite::Result<()> {
        match self {
            StoreKind::Stm => create_stm_vec_table(conn, dim),
            StoreKind::Ltm => create_ltm_vec_tables(conn, dim),
        }
    }
}

/// STM schema version: 7 (v1 base schema + meta, v2 single tenant, v3 graph
/// and dataId indexes, v4 stemmed fact index + searchable dialogue + entity
/// kind, v5 searchable fact questions, v6 fact graph, v7 cleaned entities).
pub const STM_SCHEMA_VERSION: i64 = 7;
/// LTM schema version: 4 (v1 base schema + meta, v2 full-text document
/// bodies, v3 stemmed document index, v4 result reports).
pub const LTM_SCHEMA_VERSION: i64 = 4;

/// State threaded through one migration run.
pub struct MigrationCtx {
    /// Vector dimension for tables a migration creates on a fresh store.
    pub dim: usize,
    /// Human-readable notes for the caller to log.
    pub warnings: Vec<String>,
}

/// One schema step, `user_version` N-1 → N. Runs inside the migration
/// transaction; must be idempotent against partially-shaped legacy stores.
pub type Migration = fn(&Transaction, &mut MigrationCtx) -> Result<()>;

const STM_MIGRATIONS: &[Migration] = &[
    stm_v1_base,
    stm_v2_single_tenant,
    stm_v3_indexes,
    stm_v4_search,
    stm_v5_questions,
    stm_v6_graph,
    stm_v7_entities,
];
const LTM_MIGRATIONS: &[Migration] = &[
    ltm_v1_base,
    ltm_v2_document_bodies,
    ltm_v3_stemming,
    ltm_v4_reports,
];

fn create_meta_table(tx: &Transaction) -> Result<()> {
    tx.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        [],
    )?;
    Ok(())
}

/// v1: the base STM schema (idempotent `CREATE … IF NOT EXISTS`, so a legacy
/// v0 store keeps its tables and data) plus the `meta` table.
fn stm_v1_base(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    init_schema(tx, ctx.dim)?;
    create_meta_table(tx)
}

/// v2: workspaces replace tenants. Every STM row moves to
/// [`WORKSPACE_TENANT`]; if the store held several tenants, their data is
/// merged into this workspace and a warning lists them.
fn stm_v2_single_tenant(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    let mut stmt = tx.prepare(
        "SELECT tenant_id FROM nodes UNION SELECT tenant_id FROM episodes
         UNION SELECT tenant_id FROM ccl_registry ORDER BY 1",
    )?;
    let tenants: Vec<String> = stmt
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    drop(stmt);

    if tenants.len() > 1 {
        ctx.warnings.push(format!(
            "store held {} tenants ({}); all merged into this workspace as '{}'. \
             Use separate workspaces to keep data apart.",
            tenants.len(),
            tenants.join(", "),
            WORKSPACE_TENANT
        ));
    }

    tx.execute("UPDATE nodes SET tenant_id = ?1", params![WORKSPACE_TENANT])?;
    tx.execute(
        "UPDATE episodes SET tenant_id = ?1",
        params![WORKSPACE_TENANT],
    )?;
    // `ccl_registry` is UNIQUE(tenant_id, name): the first definition of each
    // layer name wins, later duplicates from other tenants are dropped.
    tx.execute(
        "UPDATE OR IGNORE ccl_registry SET tenant_id = ?1",
        params![WORKSPACE_TENANT],
    )?;
    tx.execute(
        "DELETE FROM ccl_registry WHERE tenant_id != ?1",
        params![WORKSPACE_TENANT],
    )?;
    Ok(())
}

/// v3: index the graph (`edges` by source and by target) and `dataId`
/// lookups (an expression index on the node payload; see
/// [`ensure_stm_data_id_index`]).
fn stm_v3_indexes(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    create_stm_edge_indexes(tx)?;
    ensure_stm_data_id_index(tx, &mut ctx.warnings)
}

/// v4: recall quality.
///
/// - The keyword index covers each fact's text and tags only, stemmed (it
///   indexed the whole JSON payload, literally); rebuilt from `nodes`.
/// - Dialogue episodes get `occurred_at`, a stemmed keyword index (built from
///   the existing turns) and a vector index (filled as new turns arrive; old
///   turns get vectors from `neurolithe reembed`).
/// - Relationship targets stored as plain facts tagged `entity` are marked
///   `kind = "entity"`, so recall stops returning bare names as hits.
fn stm_v4_search(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    // The episode vectors must match the store's existing vectors.
    let dim = vec_table_dim(tx, "vec_nodes")?.unwrap_or(ctx.dim);
    init_schema(tx, dim)?;
    let entities = tx.execute(
        "UPDATE nodes SET payload = json_set(payload, '$.kind', 'entity')
         WHERE json_valid(payload)
           AND json_extract(payload, '$.kind') IS NULL
           AND json_extract(payload, '$.dataId') IS NULL
           AND json_extract(payload, '$.tags') = json('[\"entity\"]')",
        [],
    )?;
    let episodes: i64 = tx.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))?;
    if episodes > 0 {
        ctx.warnings.push(format!(
            "{episodes} dialogue turn(s) stored before this version are now keyword-searchable; \
             to make them searchable by meaning too, run `neurolithe reembed`."
        ));
    }
    if entities > 0 {
        tracing::info!("marked {entities} relationship target(s) as entity nodes");
    }
    Ok(())
}

/// v5: the keyword index gets a `questions` column — the questions each fact
/// answers (see `domain::fact_key`) — and is rebuilt from `nodes`. Facts
/// stored before this version have no questions; `neurolithe enrich` writes
/// them.
fn stm_v5_questions(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    let dim = vec_table_dim(tx, "vec_nodes")?.unwrap_or(ctx.dim);
    init_schema(tx, dim)?;
    let facts: i64 = tx.query_row(
        "SELECT COUNT(*) FROM nodes
         WHERE status = 'active' AND json_valid(payload)
           AND json_extract(payload, '$.kind') IS NULL
           AND json_extract(payload, '$.dataId') IS NULL
           AND json_extract(payload, '$.questions') IS NULL",
        [],
        |r| r.get(0),
    )?;
    if facts > 0 {
        ctx.warnings.push(format!(
            "{facts} active fact(s) stored before this version are found by their own words \
             only. To make them findable by the questions they answer too, run \
             `neurolithe enrich` (one model call per dialogue turn or per 20 facts)."
        ));
    }
    Ok(())
}

/// v6: the fact graph (see `domain::graph`).
///
/// - Edge dates become `YYYY-MM-DD` text (a bare year or month was stored as
///   is, sometimes as an integer, and failed recall); a non-date is cleared.
/// - Entity nodes are keyed (`graph_keys`): nodes whose names have the same
///   key ("Ana's kids", "ana's children") merge into the oldest, their edges
///   moved to it; duplicate edges are dropped; entity vectors are dropped
///   (entities are found by key now). Each entity edge gets its role.
/// - Facts with a resolved time expression link to their periods; document
///   facts link to their tags (a year tag to that year).
///
/// No model or embedding calls: existing stores get their graph from what
/// they already hold. Facts stored before v0.7 have only the entities their
/// extraction named; re-ingesting gives them the fuller v0.7 links.
fn stm_v6_graph(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    use crate::domain::graph::{TagLink, entity_graph_key, entity_key, entity_type, tag_link};
    use crate::domain::models::TenantId;
    use crate::domain::ports::EntityLink;
    use crate::domain::when::normalize_edge_date;
    use crate::infrastructure::repository::graph_leg::{link_entity_in, link_period_in};

    let dim = vec_table_dim(tx, "vec_nodes")?.unwrap_or(ctx.dim);
    init_schema(tx, dim)?;

    // 1. Edge dates.
    let dates: Vec<(i64, Option<String>, Option<String>)> = {
        let mut stmt = tx.prepare(
            "SELECT rowid, CAST(valid_from AS TEXT), CAST(valid_until AS TEXT) FROM edges
             WHERE valid_from IS NOT NULL OR valid_until IS NOT NULL",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    let mut repaired = 0;
    for (rowid, from, until) in dates {
        let f = from.as_deref().and_then(|d| normalize_edge_date(d, false));
        let u = until.as_deref().and_then(|d| normalize_edge_date(d, true));
        if f != from || u != until {
            tx.execute(
                "UPDATE edges SET valid_from = ?1, valid_until = ?2 WHERE rowid = ?3",
                params![f, u, rowid],
            )?;
            repaired += 1;
        }
    }

    // 2. One node per entity key.
    let entities: Vec<(i64, String, String)> = {
        let mut stmt = tx.prepare(
            "SELECT id, tenant_id, payload FROM nodes
             WHERE json_valid(payload) AND json_extract(payload, '$.kind') = 'entity'
             ORDER BY id",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    let mut merged = 0;
    for (id, tenant, payload) in entities {
        let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
        let Some(key) = v["fact"].as_str().and_then(entity_key) else {
            continue;
        };
        let gkey = entity_graph_key(&key);
        let survivor: Option<i64> = tx
            .query_row(
                "SELECT node_id FROM graph_keys WHERE tenant_id = ?1 AND key = ?2",
                params![tenant, gkey],
                |r| r.get(0),
            )
            .optional()?;
        match survivor {
            None => {
                tx.execute(
                    "INSERT INTO graph_keys (tenant_id, key, node_id) VALUES (?1, ?2, ?3)",
                    params![tenant, gkey, id],
                )?;
            }
            Some(keep) if keep != id => {
                tx.execute(
                    "UPDATE edges SET target_id = ?1 WHERE target_id = ?2",
                    params![keep, id],
                )?;
                tx.execute(
                    "UPDATE edges SET source_id = ?1 WHERE source_id = ?2",
                    params![keep, id],
                )?;
                tx.execute("DELETE FROM vec_nodes WHERE node_id = ?1", params![id])?;
                tx.execute("DELETE FROM nodes WHERE id = ?1", params![id])?;
                merged += 1;
            }
            Some(_) => {}
        }
    }
    tx.execute(
        "DELETE FROM edges WHERE rowid NOT IN (
             SELECT MIN(rowid) FROM edges GROUP BY source_id, target_id, relation)",
        [],
    )?;
    // Roles of entity edges, from the entity's type where it has one.
    let untyped: Vec<(i64, Option<String>)> = {
        let mut stmt = tx.prepare(
            "SELECT e.rowid, json_extract(n.payload, '$.type') FROM edges e
             JOIN nodes n ON n.id = e.target_id
             WHERE e.role IS NULL AND json_valid(n.payload)
               AND json_extract(n.payload, '$.kind') = 'entity'",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (rowid, t) in untyped {
        tx.execute(
            "UPDATE edges SET role = ?1 WHERE rowid = ?2",
            params![entity_type(t.as_deref()), rowid],
        )?;
    }

    // 3. Facts → periods, documents → tags.
    let facts: Vec<(i64, String, String, String)> = {
        let mut stmt = tx.prepare(
            "SELECT id, tenant_id, ccl, payload FROM nodes
             WHERE status = 'active' AND json_valid(payload)
               AND json_extract(payload, '$.kind') IS NULL
               AND (json_extract(payload, '$.when.from') IS NOT NULL
                    OR json_extract(payload, '$.dataId') IS NOT NULL)",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    let (mut dated, mut documents) = (0, 0);
    for (id, tenant, ccl, payload) in facts {
        let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
        let tenant = TenantId(tenant);
        if let (Some(from), Some(to)) = (v["when"]["from"].as_str(), v["when"]["to"].as_str()) {
            link_period_in(tx, &tenant, id, from, to, &ccl)?;
            dated += 1;
        }
        if v.get("dataId").is_some() {
            for tag in v["tags"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|t| t.as_str())
            {
                match tag_link(tag) {
                    Some(TagLink::Period(from, to)) => {
                        link_period_in(tx, &tenant, id, &from, &to, &ccl)?
                    }
                    Some(TagLink::Topic(name)) => link_entity_in(
                        tx,
                        &tenant,
                        id,
                        &EntityLink {
                            label: None,
                            name,
                            entity_type: "topic",
                            relation: "tagged".into(),
                            ccl: ccl.clone(),
                            valid_from: None,
                            valid_until: None,
                        },
                    )?,
                    None => {}
                }
            }
            documents += 1;
        }
    }
    tracing::info!(
        "fact graph: {repaired} edge date(s) repaired, {merged} duplicate entit(ies) merged, \
         {dated} dated fact(s) linked to periods, {documents} document(s) linked to tags"
    );
    Ok(())
}

/// v7: the fact graph's entities cleaned up (v0.8), from what the store
/// holds — no model or embedding calls:
///
/// - entity nodes that are not entities (`domain::graph::is_entity_name`:
///   picture descriptions, abstract phrases, restatements) are removed with
///   their edges;
/// - each fact → entity relation becomes one of `domain::graph::RELATIONS`,
///   the old wording kept as the edge's label;
/// - owned groups link to their wider group ("Ana's younger kids" → "Ana's
///   kids" → "Ana's family" → "Ana", `domain::graph::group_parent`).
///
/// What it cannot do is merge names only the extractor knows mean the same
/// thing ("the café" and "Blue Door café"): re-ingesting does that.
fn stm_v7_entities(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    use crate::domain::graph::{
        GROUP_ROLE, OWNER_ROLE, TIME_ROLE, canonical_relation, is_entity_name,
    };
    use crate::infrastructure::repository::graph_leg::entity_node;

    let dim = vec_table_dim(tx, "vec_nodes")?.unwrap_or(ctx.dim);
    init_schema(tx, dim)?;

    let entities: Vec<(i64, String, String, String)> = {
        let mut stmt = tx.prepare(
            "SELECT id, tenant_id, ccl, payload FROM nodes
             WHERE json_valid(payload) AND json_extract(payload, '$.kind') = 'entity'
             ORDER BY id",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?
    };

    // 1. Not entities: gone, with their edges and keys.
    let mut removed = 0;
    let mut kept = Vec::new();
    for (id, tenant, ccl, payload) in entities {
        let v: serde_json::Value = serde_json::from_str(&payload).unwrap_or_default();
        let name = v["fact"].as_str().unwrap_or("").to_string();
        if is_entity_name(&name) {
            let t = v["type"].as_str().unwrap_or("thing").to_string();
            kept.push((tenant, ccl, name, t));
            continue;
        }
        tx.execute(
            "DELETE FROM edges WHERE source_id = ?1 OR target_id = ?1",
            params![id],
        )?;
        tx.execute("DELETE FROM graph_keys WHERE node_id = ?1", params![id])?;
        tx.execute("DELETE FROM vec_nodes WHERE node_id = ?1", params![id])?;
        tx.execute("DELETE FROM nodes WHERE id = ?1", params![id])?;
        removed += 1;
    }

    // 2. Relations from the fixed set; the old wording becomes the label.
    let edges: Vec<(i64, String)> = {
        let mut stmt = tx.prepare(
            "SELECT rowid, relation FROM edges
             WHERE IFNULL(role, '') NOT IN (?1, ?2, ?3)",
        )?;
        stmt.query_map(params![TIME_ROLE, GROUP_ROLE, OWNER_ROLE], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<rusqlite::Result<_>>()?
    };
    let mut relabelled = 0;
    for (rowid, relation) in edges {
        let canonical = canonical_relation(&relation);
        if canonical != relation {
            tx.execute(
                "UPDATE edges SET relation = ?1, label = COALESCE(label, ?2) WHERE rowid = ?3",
                params![canonical, relation, rowid],
            )?;
            relabelled += 1;
        }
    }
    tx.execute(
        "DELETE FROM edges WHERE rowid NOT IN (
             SELECT MIN(rowid) FROM edges GROUP BY source_id, target_id, relation)",
        [],
    )?;

    // 3. Owned groups → their wider group.
    let before: i64 = tx.query_row(
        "SELECT COUNT(*) FROM edges WHERE role IN (?1, ?2)",
        params![GROUP_ROLE, OWNER_ROLE],
        |r| r.get(0),
    )?;
    for (tenant, ccl, name, t) in kept {
        entity_node(tx, &tenant, &name, &t, &ccl)?;
    }
    let after: i64 = tx.query_row(
        "SELECT COUNT(*) FROM edges WHERE role IN (?1, ?2)",
        params![GROUP_ROLE, OWNER_ROLE],
        |r| r.get(0),
    )?;
    tracing::info!(
        "entities: {removed} non-entit(ies) removed, {relabelled} relation(s) mapped to the \
         fixed set, {} group link(s) added",
        after - before
    );
    Ok(())
}

/// Create the STM dataId expression index unless a node payload is not
/// valid JSON. Building the index evaluates every payload, and a malformed
/// one would fail the build (and with it the migration or open, locking the
/// user out of the store). Instead it is skipped with a warning; the next
/// open retries (see [`heal_stm_indexes`]).
fn ensure_stm_data_id_index(conn: &Connection, warnings: &mut Vec<String>) -> Result<()> {
    let malformed: i64 = conn.query_row(
        "SELECT COUNT(*) FROM nodes WHERE NOT json_valid(payload)",
        [],
        |r| r.get(0),
    )?;
    if malformed == 0 {
        create_stm_data_id_index(conn)?;
    } else {
        warnings.push(format!(
            "{malformed} node(s) have a payload that is not valid JSON, so the dataId index \
             was not created. Until those rows are fixed or deleted, every dataId lookup that \
             reaches them fails with \"malformed JSON\" (inspect trace, forgetting a dataId, \
             document upserts). Find them with: \
             SELECT id FROM nodes WHERE NOT json_valid(payload). \
             The index is created on the next open once they are gone."
        ));
    }
    Ok(())
}

/// At every open of an up-to-date STM store: re-create the dataId index if
/// v3 had to skip it and the store has since been repaired.
fn heal_stm_indexes(conn: &Connection, kind: StoreKind, warnings: &mut Vec<String>) -> Result<()> {
    if kind != StoreKind::Stm {
        return Ok(());
    }
    let has_index: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_nodes_data_id')",
        [],
        |r| r.get(0),
    )?;
    if !has_index {
        ensure_stm_data_id_index(conn, warnings)?;
    }
    Ok(())
}

/// At every open of an LTM store: bring the document-body objects up to date
/// (idempotent; adds `backfilled` to a store made before it existed, W3R-8),
/// then drop bodies no leaf carries (W3R-1). Forgetting a document must not
/// leave its full text on disk, and a body can outlive its leaves if it was
/// written by an older build or a crash came between the two.
fn drop_orphan_document_bodies(conn: &Connection, kind: StoreKind) -> Result<()> {
    if kind != StoreKind::Ltm || !table_exists(conn, "doc_bodies")? {
        return Ok(());
    }
    create_ltm_doc_bodies(conn)?;
    let dropped = conn.execute(
        "DELETE FROM doc_bodies WHERE data_id NOT IN (SELECT data_id FROM leaves)",
        [],
    )?;
    if dropped > 0 {
        tracing::debug!("dropped {dropped} orphan document bod(ies)");
    }
    Ok(())
}

/// v1: the base LTM schema plus the `meta` table.
fn ltm_v1_base(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    init_ltm_schema(tx, ctx.dim)?;
    create_meta_table(tx)
}

/// v2: each document's full text, for recall's keyword leg (see
/// [`create_ltm_doc_bodies`]). A v1 store never kept the full text, so each
/// existing document is backfilled with the best it has, its title and
/// summary, and the user is told how to index the whole text.
fn ltm_v2_document_bodies(tx: &Transaction, ctx: &mut MigrationCtx) -> Result<()> {
    create_ltm_doc_bodies(tx)?;
    let backfilled = tx.execute(
        "INSERT OR IGNORE INTO doc_bodies (data_id, title, body, backfilled)
         SELECT l.data_id, n.name, n.summary, 1
         FROM leaves l JOIN tree_nodes n ON n.id = l.tree_node_id
         ORDER BY l.tree_node_id",
        [],
    )?;
    if backfilled > 0 {
        ctx.warnings.push(format!(
            "{backfilled} document(s) filed before full-text recall are keyword-searchable by \
             their title and summary only (the full text was never stored). To make a \
             document's whole text searchable, file it again: remember_document with the same \
             data_id (or, in Kafka mode, re-send its document event)."
        ));
    }
    Ok(())
}

/// v3: the document-body keyword index stems words (rebuilt from the stored
/// bodies; see [`create_ltm_doc_bodies`]).
fn ltm_v3_stemming(tx: &Transaction, _ctx: &mut MigrationCtx) -> Result<()> {
    create_ltm_doc_bodies(tx)?;
    Ok(())
}

/// v4: result reports from real use (see [`create_ltm_reports`]).
fn ltm_v4_reports(tx: &Transaction, _ctx: &mut MigrationCtx) -> Result<()> {
    create_ltm_reports(tx)?;
    Ok(())
}

/// What [`prepare_store`] did, for the caller to log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepareReport {
    pub from_version: i64,
    pub to_version: i64,
    /// The automatic pre-migration backup, if one was taken.
    pub backup: Option<PathBuf>,
    pub warnings: Vec<String>,
}

/// Open-time preparation of a store: version guard, kind guard, automatic
/// backup + migrations, `meta` bookkeeping, and the embedding identity check.
///
/// `db_path` is the store's file (used for backups and messages); `None` for an
/// in-memory store. Errors are actionable: a newer store asks for a newer
/// binary; an embedding mismatch points at `neurolithe reembed`.
pub fn prepare_store(
    conn: &Connection,
    kind: StoreKind,
    db_path: Option<&Path>,
    embedding: &EmbeddingIdentity,
) -> Result<PrepareReport> {
    let mut report = migrate_store(conn, kind, db_path, embedding.dim)?;
    check_embedding(conn, kind, db_path, embedding, &mut report.warnings)?;
    Ok(report)
}

/// Version/kind guards, backup and migrations — without the embedding check
/// (used by `reembed`, which is how a mismatched store gets fixed).
pub fn migrate_store(
    conn: &Connection,
    kind: StoreKind,
    db_path: Option<&Path>,
    dim: usize,
) -> Result<PrepareReport> {
    let label = store_label(kind, db_path);
    let from_version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    let latest = kind.latest_version();

    if from_version > latest {
        bail!(
            "{label} has schema version {from_version}, but this neurolithe build supports \
             up to {latest}. It was written by a newer version — upgrade neurolithe to open it."
        );
    }
    check_kind(conn, kind, &label)?;

    let mut report = PrepareReport {
        from_version,
        to_version: from_version,
        backup: None,
        warnings: Vec::new(),
    };
    if from_version == latest {
        heal_stm_indexes(conn, kind, &mut report.warnings)?;
        drop_orphan_document_bodies(conn, kind)?;
        return Ok(report);
    }

    // An existing store (any user table) is backed up before it is touched.
    if let Some(path) = db_path
        && has_user_tables(conn)?
    {
        let backup = backup_store(conn, path, &format!("v{from_version}"))
            .with_context(|| format!("backing up {label} before migrating it"))?;
        report.backup = Some(backup);
    }

    let mut ctx = MigrationCtx {
        dim,
        warnings: Vec::new(),
    };
    let tx = conn.unchecked_transaction()?;
    for (i, migration) in kind
        .migrations()
        .iter()
        .enumerate()
        .skip(from_version as usize)
    {
        migration(&tx, &mut ctx)
            .with_context(|| format!("migrating {label} to schema v{}", i + 1))?;
    }
    set_meta(&tx, "schema_version", &latest.to_string())?;
    set_meta(&tx, "store_kind", kind.as_str())?;
    tx.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('created_at', datetime('now'))",
        [],
    )?;
    tx.pragma_update(None, "user_version", latest)?;
    tx.commit()?;
    drop_orphan_document_bodies(conn, kind)?;

    report.to_version = latest;
    report.warnings = ctx.warnings;
    Ok(report)
}

/// Refuse to migrate/open a file that is the *other* kind of store.
fn check_kind(conn: &Connection, kind: StoreKind, label: &str) -> Result<()> {
    if table_exists(conn, "meta")? {
        if let Some(stored) = get_meta(conn, "store_kind")?
            && stored != kind.as_str()
        {
            bail!("{label} is a '{stored}' store, not '{}'", kind.as_str());
        }
        return Ok(());
    }
    let (own, other) = kind.signature_tables();
    if table_exists(conn, other)? && !table_exists(conn, own)? {
        bail!(
            "{label} looks like a legacy '{}' store (it has `{other}`, not `{own}`)",
            if kind == StoreKind::Stm { "ltm" } else { "stm" }
        );
    }
    Ok(())
}

/// Compare the store's recorded embedding identity with the configured one.
/// A store without a recorded identity (fresh or legacy) adopts the configured
/// one — rebuilding its (empty) vector tables if their dimension differs — or,
/// if it already holds vectors of another dimension, is refused.
fn check_embedding(
    conn: &Connection,
    kind: StoreKind,
    db_path: Option<&Path>,
    embedding: &EmbeddingIdentity,
    warnings: &mut Vec<String>,
) -> Result<()> {
    let label = store_label(kind, db_path);
    let stored_model = get_meta(conn, "embedding_model")?;
    let stored_dim = get_meta(conn, "embedding_dim")?.and_then(|d| d.parse::<usize>().ok());

    if let (Some(model), Some(dim)) = (&stored_model, stored_dim) {
        if *model != embedding.model || dim != embedding.dim {
            bail!(mismatch_message(&label, model, dim, embedding));
        }
        return Ok(());
    }

    // No identity recorded yet.
    let vectors = count_vectors(conn, kind)?;
    let table_dim = vec_table_dim(conn, kind.vec_tables()[0])?;
    if let Some(table_dim) = table_dim
        && table_dim != embedding.dim
    {
        if vectors > 0 {
            bail!(mismatch_message(
                &label,
                "an unrecorded model",
                table_dim,
                embedding
            ));
        }
        // Empty index at the wrong size: rebuild it at the embedder's size.
        drop_vec_tables(conn, kind.vec_tables())?;
        kind.create_vec_tables(conn, embedding.dim)?;
    }
    if vectors > 0 {
        warnings.push(format!(
            "{label} predates embedding metadata; assuming its {vectors} vector(s) came from \
             '{}' ({}-dim). If they did not, run `neurolithe reembed`.",
            embedding.model, embedding.dim
        ));
    }
    record_embedding(conn, embedding)?;
    Ok(())
}

fn mismatch_message(
    label: &str,
    stored_model: &str,
    stored_dim: usize,
    configured: &EmbeddingIdentity,
) -> String {
    format!(
        "{label} was embedded with {stored_model} ({stored_dim}-dim), but the configured \
         embedder is '{}' ({}-dim). Its vectors cannot be searched with the new model. \
         Run `neurolithe reembed` (with `--workspace <name>` for a non-default workspace) \
         to re-embed it, or switch the embedding config back.",
        configured.model, configured.dim
    )
}

/// Write the embedding identity into `meta`.
pub(crate) fn record_embedding(conn: &Connection, embedding: &EmbeddingIdentity) -> Result<()> {
    set_meta(conn, "embedding_provider", &embedding.provider)?;
    set_meta(conn, "embedding_model", &embedding.model)?;
    set_meta(conn, "embedding_dim", &embedding.dim.to_string())?;
    Ok(())
}

fn count_vectors(conn: &Connection, kind: StoreKind) -> Result<i64> {
    let mut total = 0;
    for table in kind.vec_tables() {
        if table_exists(conn, table)? {
            total += conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| {
                r.get::<_, i64>(0)
            })?;
        }
    }
    Ok(total)
}

/// Read one `meta` value (`None` if the table or key is absent).
pub fn get_meta(conn: &Connection, key: &str) -> Result<Option<String>> {
    if !table_exists(conn, "meta")? {
        return Ok(None);
    }
    Ok(conn
        .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
        .optional()?)
}

fn set_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

fn table_exists(conn: &Connection, name: &str) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        [name],
        |r| r.get(0),
    )?)
}

fn has_user_tables(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%')",
        [],
        |r| r.get(0),
    )?)
}

fn store_label(kind: StoreKind, db_path: Option<&Path>) -> String {
    match db_path {
        Some(p) => format!("{} store '{}'", kind.as_str().to_uppercase(), p.display()),
        None => format!("{} store (in-memory)", kind.as_str().to_uppercase()),
    }
}

/// Snapshot the store with `VACUUM INTO` next to it:
/// `<file>.bak-<tag>-<unix-secs>[-n]`. Returns the backup path.
///
/// The destination is first created **empty with owner-only permissions**
/// (`create_new`, mode 0600 on unix) and only then filled — SQLite accepts an
/// existing empty file as a `VACUUM INTO` target — so the copy is never
/// readable under the process umask, not even briefly (P2R-9). `create_new`
/// also makes the name reservation race-free.
pub fn backup_store(conn: &Connection, db_path: &Path, tag: &str) -> Result<PathBuf> {
    let target = reserve_private_file(db_path, tag)?;
    let target_str = target
        .to_str()
        .context("backup path is not valid UTF-8")?
        .to_string();
    if let Err(e) = conn.execute("VACUUM INTO ?1", [&target_str]) {
        let _ = std::fs::remove_file(&target);
        return Err(e.into());
    }
    Ok(target)
}

/// Atomically create a new, empty, owner-only file named
/// `<db_path>.bak-<tag>-<unix-secs>[-n]` (the first free name) and return it.
pub(crate) fn reserve_private_file(db_path: &Path, tag: &str) -> Result<PathBuf> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let base = format!("{}.bak-{tag}-{secs}", db_path.display());
    for n in 0..1000 {
        let candidate = if n == 0 {
            PathBuf::from(&base)
        } else {
            PathBuf::from(format!("{base}-{n}"))
        };
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(_) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("creating backup file {}", candidate.display()));
            }
        }
    }
    bail!("no free backup file name for {base}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::embedding_codec::as_blob;

    fn ident(model: &str, dim: usize) -> EmbeddingIdentity {
        EmbeddingIdentity {
            provider: "test".into(),
            model: model.into(),
            dim,
        }
    }

    fn version(conn: &Connection) -> i64 {
        conn.query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap()
    }

    fn file_store(dir: &tempfile::TempDir, name: &str) -> (Connection, PathBuf) {
        let path = dir.path().join(name);
        (init_db(Some(&path)).unwrap(), path)
    }

    fn backups(dir: &tempfile::TempDir) -> Vec<String> {
        std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".bak-"))
            .collect()
    }

    fn insert_node(conn: &Connection, tenant: &str, fact: &str, emb: &[f32]) {
        conn.execute(
            "INSERT INTO nodes (tenant_id, payload) VALUES (?1, json_object('fact', ?2))",
            params![tenant, fact],
        )
        .unwrap();
        let id = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO vec_nodes (node_id, embedding) VALUES (?1, ?2)",
            params![id, as_blob(emb)],
        )
        .unwrap();
    }

    /// A fresh store is created at the latest version with full metadata, and
    /// no backup (nothing to protect).
    #[test]
    fn fresh_store_gets_latest_version_and_meta() {
        let dir = tempfile::tempdir().unwrap();
        let (conn, path) = file_store(&dir, "stm.sqlite");
        let report = prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();

        assert_eq!(
            (report.from_version, report.to_version),
            (0, STM_SCHEMA_VERSION)
        );
        assert_eq!(report.backup, None);
        assert_eq!(version(&conn), STM_SCHEMA_VERSION);
        assert_eq!(
            get_meta(&conn, "store_kind").unwrap().as_deref(),
            Some("stm")
        );
        assert_eq!(
            get_meta(&conn, "schema_version").unwrap(),
            Some(STM_SCHEMA_VERSION.to_string())
        );
        assert_eq!(
            get_meta(&conn, "embedding_model").unwrap().as_deref(),
            Some("m")
        );
        assert_eq!(
            get_meta(&conn, "embedding_dim").unwrap().as_deref(),
            Some("4")
        );
        assert_eq!(
            get_meta(&conn, "embedding_provider").unwrap().as_deref(),
            Some("test")
        );
        assert!(get_meta(&conn, "created_at").unwrap().is_some());
        assert_eq!(vec_table_dim(&conn, "vec_nodes").unwrap(), Some(4));
        assert!(backups(&dir).is_empty());

        // Re-opening is a no-op.
        let again = prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();
        assert_eq!(
            (again.from_version, again.to_version),
            (STM_SCHEMA_VERSION, STM_SCHEMA_VERSION)
        );
    }

    /// A legacy (v0) STM store with several tenants is backed up, migrated to
    /// the single workspace tenant (with a warning), and its CCL duplicates
    /// collapse onto one definition per name.
    #[test]
    fn legacy_store_is_backed_up_and_tenants_merged() {
        let dir = tempfile::tempdir().unwrap();
        let (conn, path) = file_store(&dir, "stm.sqlite");
        init_schema(&conn, 4).unwrap(); // legacy: schema, no meta, user_version 0
        insert_node(&conn, "legacy", "a", &[1.0, 0.0, 0.0, 0.0]);
        insert_node(&conn, "t1", "b", &[0.0, 1.0, 0.0, 0.0]);
        conn.execute(
            "INSERT INTO episodes (tenant_id, session_id, raw_dialogue) VALUES ('t1', 's', 'x')",
            [],
        )
        .unwrap();
        for t in ["legacy", "t1"] {
            conn.execute(
                "INSERT INTO ccl_registry (tenant_id, name, description) VALUES (?1, 'dream', 'd')",
                [t],
            )
            .unwrap();
        }

        let report = prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();

        assert_eq!(
            (report.from_version, report.to_version),
            (0, STM_SCHEMA_VERSION)
        );
        let backup = report.backup.expect("existing store is backed up");
        assert!(backup.exists());
        // The backup is the pre-migration store: still two tenants, no meta.
        let old = Connection::open(&backup).unwrap();
        let old_tenants: i64 = old
            .query_row("SELECT COUNT(DISTINCT tenant_id) FROM nodes", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(old_tenants, 2);

        let tenants: Vec<String> = conn
            .prepare("SELECT DISTINCT tenant_id FROM nodes UNION SELECT tenant_id FROM episodes UNION SELECT tenant_id FROM ccl_registry")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(tenants, vec![WORKSPACE_TENANT.to_string()]);
        let ccl: i64 = conn
            .query_row("SELECT COUNT(*) FROM ccl_registry", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ccl, 1);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("legacy") && w.contains("t1")),
            "{:?}",
            report.warnings
        );
        // The legacy vectors are adopted with a note.
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("predates embedding metadata"))
        );
    }

    /// A single-tenant legacy store migrates without a merge warning.
    #[test]
    fn single_tenant_migration_does_not_warn_about_merging() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        insert_node(&conn, "legacy", "a", &[1.0, 0.0, 0.0, 0.0]);
        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert!(!report.warnings.iter().any(|w| w.contains("tenants")));
        let t: String = conn
            .query_row("SELECT tenant_id FROM nodes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(t, WORKSPACE_TENANT);
    }

    /// E2: an existing v1 LTM store (no document bodies) is backed up and
    /// brought to v2: the full-text body index exists, each document is
    /// backfilled with the best text v1 kept (its title + summary), and the
    /// user is told how to get full-text recall for those older documents.
    #[test]
    fn ltm_v1_store_gets_document_bodies_backfilled() {
        let dir = tempfile::tempdir().unwrap();
        let (conn, path) = file_store(&dir, "ltm.sqlite");
        // A v1 store: today's schema minus the v2 objects, with two leaves
        // (one document filed twice keeps a single body).
        crate::infrastructure::schema::init_ltm_schema(&conn, 4).unwrap();
        conn.execute_batch(
            "DROP TRIGGER leaves_ad_doc_body; DROP TABLE fts_doc_bodies; DROP TABLE doc_bodies;
             CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO meta VALUES ('store_kind', 'ltm'), ('schema_version', '1');
             INSERT INTO tree_nodes (id, name, summary, kind) VALUES
                 (10, 'Lease', 'the flat lease, runs to 2027', 'leaf'),
                 (11, 'Lease', 'the flat lease, runs to 2027', 'leaf'),
                 (12, 'Recipe', 'grandmother''s plum cake', 'leaf');
             INSERT INTO leaves (tree_node_id, data_id) VALUES
                 (10, 'doc_lease'), (11, 'doc_lease'), (12, 'doc_cake');
             PRAGMA user_version = 1;",
        )
        .unwrap();

        let report = migrate_store(&conn, StoreKind::Ltm, Some(&path), 4).unwrap();
        assert_eq!((report.from_version, report.to_version), (1, 4));
        assert_eq!(LTM_SCHEMA_VERSION, 4);
        assert!(report.backup.is_some(), "backed up before migrating");
        assert_eq!(backups(&dir).len(), 1);

        let found = |q: &str| -> Vec<String> {
            let mut stmt = conn
                .prepare(
                    "SELECT b.data_id FROM fts_doc_bodies f JOIN doc_bodies b ON b.id = f.rowid
                     WHERE fts_doc_bodies MATCH ?1 ORDER BY 1",
                )
                .unwrap();
            stmt.query_map([q], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap()
        };
        assert_eq!(
            found("lease"),
            ["doc_lease"],
            "title and summary indexed once"
        );
        assert_eq!(found("plum"), ["doc_cake"]);
        let flagged: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM doc_bodies WHERE backfilled = 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(flagged, 2, "backfilled stand-ins are marked (W3R-7)");
        let note = report.warnings.join("\n");
        assert!(
            note.contains("2 document") && note.contains("remember_document"),
            "{note}"
        );

        // Idempotent: opening again changes nothing.
        let again = migrate_store(&conn, StoreKind::Ltm, Some(&path), 4).unwrap();
        assert_eq!(again.from_version, 4);
        assert!(again.warnings.is_empty());
    }

    /// W3R-1: every open of an LTM store drops orphan document bodies (text
    /// no leaf carries any more), so no full text lingers on disk.
    #[test]
    fn ltm_open_drops_orphan_bodies() {
        let conn = init_db(None as Option<&String>).unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        conn.execute_batch(
            "INSERT INTO tree_nodes (id, name, kind) VALUES (1, 'kept', 'leaf');
             INSERT INTO leaves (tree_node_id, data_id) VALUES (1, 'kept');
             INSERT INTO doc_bodies (data_id, body) VALUES ('kept', 'k'), ('orphan', 'o');",
        )
        .unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        let ids: Vec<String> = conn
            .prepare("SELECT data_id FROM doc_bodies ORDER BY 1")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(ids, ["kept"]);
    }

    /// W3R-8: a v2 store made before `doc_bodies.backfilled` existed gets the
    /// column on open (old rows read 0, real text), so filing still works.
    #[test]
    fn ltm_open_adds_missing_backfilled_column() {
        let conn = init_db(None as Option<&String>).unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        conn.execute_batch(
            "INSERT INTO tree_nodes (id, name, kind) VALUES (1, 'n', 'leaf');
             INSERT INTO leaves (tree_node_id, data_id) VALUES (1, 'old');
             INSERT INTO doc_bodies (data_id, body) VALUES ('old', 'old text');
             ALTER TABLE doc_bodies DROP COLUMN backfilled;",
        )
        .unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        let repo = crate::infrastructure::ltm_repository::SqliteLtmRepository::new(conn);
        use crate::domain::ltm::LtmRepository;
        repo.put_document_body("new", "t", "new text").unwrap();
        let old: i64 = repo
            .conn_for_tests()
            .query_row(
                "SELECT backfilled FROM doc_bodies WHERE data_id = 'old'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(old, 0, "existing rows count as real text");
    }

    /// A fresh LTM store starts at v2 with the body index and no note.
    #[test]
    fn fresh_ltm_store_has_document_bodies() {
        let conn = init_db(None as Option<&String>).unwrap();
        let report = migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        assert_eq!(report.to_version, 4);
        assert!(table_exists(&conn, "result_reports").unwrap());
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert!(table_exists(&conn, "doc_bodies").unwrap());
        assert!(table_exists(&conn, "fts_doc_bodies").unwrap());
    }

    /// P2R-9: the backup destination exists as an empty 0600 file *before*
    /// any data is written into it, and backups get distinct names.
    #[cfg(unix)]
    #[test]
    fn backup_file_is_private_before_it_is_filled() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("stm.sqlite");

        let reserved = reserve_private_file(&db, "t").unwrap();
        let meta = std::fs::metadata(&reserved).unwrap();
        assert_eq!(meta.len(), 0, "reserved empty");
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        let second = reserve_private_file(&db, "t").unwrap();
        assert_ne!(reserved, second, "a taken name is never reused");

        // The full backup fills a reserved file and keeps it private.
        let (conn, path) = file_store(&dir, "live.sqlite");
        prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();
        let backup = backup_store(&conn, &path, "manual").unwrap();
        let meta = std::fs::metadata(&backup).unwrap();
        assert!(meta.len() > 0);
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        let copy = Connection::open(&backup).unwrap();
        assert_eq!(
            get_meta(&copy, "store_kind").unwrap().as_deref(),
            Some("stm")
        );
    }

    /// A store written by a newer binary is refused, untouched.
    #[test]
    fn newer_store_is_refused() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Ltm, None, &ident("m", 4)).unwrap();
        conn.pragma_update(None, "user_version", LTM_SCHEMA_VERSION + 1)
            .unwrap();

        let err = prepare_store(&conn, StoreKind::Ltm, None, &ident("m", 4))
            .unwrap_err()
            .to_string();
        assert!(err.contains("newer version"), "{err}");
    }

    /// A different embedding model or dimension is refused with a pointer at
    /// `neurolithe reembed`.
    #[test]
    fn embedding_mismatch_is_refused_with_reembed_hint() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("model-a", 4)).unwrap();

        for other in [ident("model-b", 4), ident("model-a", 8)] {
            let err = prepare_store(&conn, StoreKind::Stm, None, &other)
                .unwrap_err()
                .to_string();
            assert!(err.contains("neurolithe reembed"), "{err}");
            assert!(err.contains("model-a"), "{err}");
        }
    }

    /// A legacy store holding vectors of another dimension is refused; an empty
    /// legacy index is simply rebuilt at the embedder's dimension.
    #[test]
    fn legacy_dimension_mismatch() {
        let with_vectors = init_db(None as Option<&String>).unwrap();
        init_schema(&with_vectors, 4).unwrap();
        insert_node(&with_vectors, "legacy", "a", &[1.0, 0.0, 0.0, 0.0]);
        let err = prepare_store(&with_vectors, StoreKind::Stm, None, &ident("m", 8))
            .unwrap_err()
            .to_string();
        assert!(err.contains("reembed") && err.contains("4-dim"), "{err}");

        let empty = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&empty, 768).unwrap();
        prepare_store(&empty, StoreKind::Ltm, None, &ident("m", 384)).unwrap();
        assert_eq!(vec_table_dim(&empty, "vec_ltm").unwrap(), Some(384));
        assert_eq!(vec_table_dim(&empty, "vec_leaves").unwrap(), Some(384));
    }

    /// Opening a store as the wrong kind is refused (both with and without meta).
    #[test]
    fn wrong_store_kind_is_refused() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert!(prepare_store(&conn, StoreKind::Ltm, None, &ident("m", 4)).is_err());

        let legacy_ltm = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&legacy_ltm, 4).unwrap();
        let err = prepare_store(&legacy_ltm, StoreKind::Stm, None, &ident("m", 4))
            .unwrap_err()
            .to_string();
        assert!(err.contains("legacy 'ltm'"), "{err}");
    }

    /// The STM indexes (v3) present in `conn`.
    fn stm_indexes(conn: &Connection) -> Vec<String> {
        let mut stmt = conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'index'
                 AND name IN ('idx_edges_source', 'idx_edges_target', 'idx_nodes_data_id')
                 ORDER BY name",
            )
            .unwrap();
        stmt.query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    /// Turn a latest-version STM store back into a v2 one (no v3 indexes).
    fn downgrade_to_v2(conn: &Connection) {
        conn.execute_batch(
            "DROP INDEX idx_edges_source; DROP INDEX idx_edges_target;
             DROP INDEX idx_nodes_data_id;
             UPDATE meta SET value = '2' WHERE key = 'schema_version';
             PRAGMA user_version = 2;",
        )
        .unwrap();
    }

    const ALL_STM_INDEXES: [&str; 3] =
        ["idx_edges_source", "idx_edges_target", "idx_nodes_data_id"];

    /// A fresh STM store carries the graph and dataId indexes (v3).
    #[test]
    fn fresh_stm_store_has_graph_and_data_id_indexes() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(STM_SCHEMA_VERSION, 7);
        assert_eq!(stm_indexes(&conn), ALL_STM_INDEXES);
    }

    /// A v2 store is backed up, then gains the v3 indexes; its data survives.
    #[test]
    fn v2_store_migrates_to_v3_with_indexes() {
        let dir = tempfile::tempdir().unwrap();
        let (conn, path) = file_store(&dir, "stm.sqlite");
        prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();
        downgrade_to_v2(&conn);
        conn.execute(
            "INSERT INTO nodes (tenant_id, payload) VALUES ('default', '{\"fact\":\"f\",\"dataId\":\"doc_1\"}')",
            [],
        )
        .unwrap();
        assert!(stm_indexes(&conn).is_empty());

        let report = prepare_store(&conn, StoreKind::Stm, Some(&path), &ident("m", 4)).unwrap();

        assert_eq!(
            (report.from_version, report.to_version),
            (2, STM_SCHEMA_VERSION)
        );
        assert!(report.backup.is_some(), "an existing store is backed up");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(stm_indexes(&conn), ALL_STM_INDEXES);
        let n: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM nodes WHERE json_extract(payload, '$.dataId') = 'doc_1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1);
    }

    /// Building the dataId expression index evaluates every payload; a row
    /// that is not valid JSON would fail the migration and lock the user out
    /// of the store. Instead the index is skipped with a warning that says
    /// what breaks (dataId lookups touching the row fail) and how to find the
    /// rows, and the edge indexes still land.
    #[test]
    fn malformed_payload_skips_only_the_data_id_index() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        downgrade_to_v2(&conn);
        conn.execute(
            "INSERT INTO nodes (tenant_id, payload) VALUES ('default', 'not json')",
            [],
        )
        .unwrap();

        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();

        assert_eq!(report.to_version, STM_SCHEMA_VERSION);
        assert_eq!(stm_indexes(&conn), ["idx_edges_source", "idx_edges_target"]);
        let warning = report
            .warnings
            .iter()
            .find(|w| w.contains("1 node") && w.contains("dataId"))
            .unwrap_or_else(|| panic!("{:?}", report.warnings));
        assert!(warning.contains("fail"), "{warning}");
        assert!(
            warning.contains("SELECT id FROM nodes WHERE NOT json_valid(payload)"),
            "{warning}"
        );
        assert!(!warning.contains("still correct"), "{warning}");
    }

    /// W2R-1: a store that skipped the dataId index heals on a later open
    /// once its malformed rows are fixed; while they remain, every open
    /// repeats the warning.
    #[test]
    fn data_id_index_is_recreated_once_payloads_are_fixed() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        downgrade_to_v2(&conn);
        conn.execute(
            "INSERT INTO nodes (tenant_id, payload) VALUES ('default', 'not json')",
            [],
        )
        .unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(stm_indexes(&conn), ["idx_edges_source", "idx_edges_target"]);

        // Still malformed: the next open warns again and doesn't fail.
        let again = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(
            (again.from_version, again.to_version),
            (STM_SCHEMA_VERSION, STM_SCHEMA_VERSION)
        );
        assert!(
            again.warnings.iter().any(|w| w.contains("dataId")),
            "{:?}",
            again.warnings
        );
        assert_eq!(stm_indexes(&conn), ["idx_edges_source", "idx_edges_target"]);

        // Fixed: the next open re-creates the index, without a warning.
        conn.execute(
            "UPDATE nodes SET payload = '{\"fact\":\"repaired\"}' WHERE NOT json_valid(payload)",
            [],
        )
        .unwrap();
        let healed = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert!(healed.warnings.is_empty(), "{:?}", healed.warnings);
        assert_eq!(stm_indexes(&conn), ALL_STM_INDEXES);
    }

    /// Rewind a latest store to the v3 search schema: the literal
    /// whole-payload `fts_nodes`, no episode indexes, no `occurred_at`.
    fn downgrade_to_v3(conn: &Connection) {
        conn.execute_batch(
            "DROP TRIGGER nodes_fts_ai; DROP TRIGGER nodes_fts_ad; DROP TRIGGER nodes_fts_au;
             DROP TABLE fts_nodes;
             DROP TRIGGER episodes_fts_ai; DROP TRIGGER episodes_fts_ad;
             DROP TRIGGER episodes_fts_au;
             DROP TABLE fts_episodes; DROP TABLE vec_episodes;
             DROP INDEX idx_episodes_session;
             ALTER TABLE episodes DROP COLUMN occurred_at;
             CREATE VIRTUAL TABLE fts_nodes USING fts5(payload, content='nodes', content_rowid='id');
             CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
                 INSERT INTO fts_nodes(rowid, payload) VALUES (new.id, new.payload);
             END;
             CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
                 INSERT INTO fts_nodes(fts_nodes, rowid, payload) VALUES ('delete', old.id, old.payload);
             END;
             CREATE TRIGGER nodes_au AFTER UPDATE ON nodes BEGIN
                 INSERT INTO fts_nodes(fts_nodes, rowid, payload) VALUES ('delete', old.id, old.payload);
                 INSERT INTO fts_nodes(rowid, payload) VALUES (new.id, new.payload);
             END;
             UPDATE meta SET value = '3' WHERE key = 'schema_version';
             PRAGMA user_version = 3;",
        )
        .unwrap();
    }

    /// v3 → v4: facts are re-indexed by their text with stemming, legacy
    /// entity nodes get `kind = entity`, and old dialogue turns become
    /// keyword-searchable (meaning-searchable after `reembed`, which the
    /// migration says).
    #[test]
    fn v3_store_migrates_to_v4_search() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        downgrade_to_v3(&conn);
        conn.execute_batch(
            r#"INSERT INTO nodes (tenant_id, payload) VALUES
                 ('default', '{"fact":"Ana painted a sunset","tags":["hobby"]}'),
                 ('default', '{"fact":"Ana","tags":["entity"]}'),
                 ('default', '{"fact":"Rex","tags":["entity"],"dataId":"doc_1"}');
               INSERT INTO episodes (tenant_id, session_id, raw_dialogue, ccl)
                 VALUES ('default', 's', 'Ana: we visited the museums', 'reality');"#,
        )
        .unwrap();

        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(
            (report.from_version, report.to_version),
            (3, STM_SCHEMA_VERSION)
        );
        assert!(
            report.warnings.iter().any(|w| w.contains("reembed")),
            "{:?}",
            report.warnings
        );

        let fts_sql: String = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name = 'fts_nodes'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(fts_sql.contains("porter"), "{fts_sql}");
        let hits = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        // Stemmed: "painting" finds "painted"; JSON keys are no longer words.
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_nodes WHERE fts_nodes MATCH 'painting'"),
            1
        );
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_nodes WHERE fts_nodes MATCH 'fact'"),
            0
        );
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_episodes WHERE fts_episodes MATCH 'museum'"),
            1
        );
        // Only the plain legacy entity is marked; a document's node is not.
        // (Nodes after the first three are v6's graph nodes: the document's
        // tag as a topic.)
        let kinds: Vec<Option<String>> = conn
            .prepare("SELECT json_extract(payload, '$.kind') FROM nodes WHERE json_valid(payload) AND id <= 3 ORDER BY id")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(kinds, [None, Some("entity".to_string()), None]);

        // A new turn after the migration is indexed by the triggers.
        conn.execute(
            "INSERT INTO episodes (tenant_id, session_id, raw_dialogue, ccl, occurred_at)
             VALUES ('default', 's', 'Ben: hiking tomorrow', 'reality', '2023-05-08')",
            [],
        )
        .unwrap();
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_episodes WHERE fts_episodes MATCH 'hike'"),
            1
        );

        // Idempotent.
        let again = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(
            (again.from_version, again.to_version),
            (STM_SCHEMA_VERSION, STM_SCHEMA_VERSION)
        );
    }

    /// v6 builds the fact graph from what a v5 store holds: integer and
    /// loose edge dates become dates, entities with one key merge (their
    /// edges moved, duplicates dropped, vectors gone), dated facts link to
    /// their months and documents to their tags.
    #[test]
    fn v5_store_migrates_to_v6_graph() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        conn.execute_batch(
            r#"DROP TABLE graph_keys;
               UPDATE meta SET value = '5' WHERE key = 'schema_version';
               PRAGMA user_version = 5;
               INSERT INTO nodes (id, tenant_id, payload) VALUES
                 (1, 'default', '{"fact":"Ana''s kids love the beach"}'),
                 (2, 'default', '{"fact":"Ana''s kids","tags":["entity"],"kind":"entity"}'),
                 (3, 'default', '{"fact":"ana''s children","tags":["entity"],"kind":"entity"}'),
                 (4, 'default', '{"fact":"Ana hiked two weekends ago (\"two weekends ago\", said 2023-07-17 = 2023-07-08 to 2023-07-09).","when":{"phrase":"two weekends ago","said":"2023-07-17","from":"2023-07-08","to":"2023-07-09"}}'),
                 (5, 'default', '{"fact":"A lease summary","tags":["lease","2024"],"dataId":"doc_1"}');
               INSERT INTO vec_nodes (node_id, embedding) VALUES (3, X'0000803F000000000000000000000000');
               INSERT INTO edges (source_id, target_id, relation, valid_from, valid_until) VALUES
                 (1, 2, 'is about', 2020, '2021-06'),
                 (1, 3, 'is about', NULL, NULL),
                 (4, 3, 'took', NULL, NULL);"#,
        )
        .unwrap();

        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(
            (report.from_version, report.to_version),
            (5, STM_SCHEMA_VERSION)
        );
        let one = |sql: &str| -> String { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        let count = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        // Dates repaired.
        assert_eq!(
            one("SELECT valid_from || '/' || valid_until FROM edges WHERE source_id = 1"),
            "2020-01-01/2021-06-30"
        );
        assert_eq!(
            count("SELECT COUNT(*) FROM edges WHERE typeof(valid_from) = 'integer'"),
            0
        );
        // Merged into node 2; its duplicate edge dropped; no entity vector.
        assert_eq!(count("SELECT COUNT(*) FROM nodes WHERE id = 3"), 0);
        assert_eq!(count("SELECT COUNT(*) FROM edges WHERE source_id = 1"), 1);
        assert_eq!(
            count("SELECT COUNT(*) FROM edges WHERE source_id = 4 AND target_id = 2"),
            1
        );
        assert_eq!(count("SELECT COUNT(*) FROM vec_nodes"), 0);
        assert_eq!(count("SELECT COUNT(*) FROM edges WHERE role = 'thing'"), 2);
        // The dated fact links to July 2023, the document to its tag and year.
        assert_eq!(
            count(
                "SELECT COUNT(*) FROM edges e JOIN graph_keys g ON g.node_id = e.target_id
                 WHERE e.source_id = 4 AND g.key = 'p:2023-07' AND e.role = 'time'"
            ),
            1
        );
        assert_eq!(
            count(
                "SELECT COUNT(*) FROM edges e JOIN graph_keys g ON g.node_id = e.target_id
                 WHERE e.source_id = 5 AND g.key IN ('e:lease', 'p:2024')"
            ),
            2
        );
        // Opening again changes nothing.
        let edges = count("SELECT COUNT(*) FROM edges");
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(count("SELECT COUNT(*) FROM edges"), edges);
    }

    /// v6 → v7: non-entities go, relations map to the fixed set (the old
    /// wording kept as the label), owned groups link to their wider group.
    #[test]
    fn v6_store_migrates_to_v7_entities() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        conn.execute_batch(
            "UPDATE meta SET value = '6' WHERE key = 'schema_version'; PRAGMA user_version = 6;",
        )
        .unwrap();
        conn.execute_batch(
            r#"INSERT INTO nodes (id, tenant_id, payload) VALUES
                 (1, 'default', '{"fact":"Ana took her kids to a pottery workshop"}'),
                 (2, 'default', '{"fact":"Ana''s younger kids","tags":["entity"],"kind":"entity","type":"person"}'),
                 (3, 'default', '{"fact":"photo of a woman and a child walking on a trail","tags":["entity"],"kind":"entity","type":"thing"}'),
                 (4, 'default', '{"fact":"family moments","tags":["entity"],"kind":"entity","type":"thing"}');
               INSERT INTO graph_keys (tenant_id, key, node_id) VALUES
                 ('default', 'e:ana younger child', 2),
                 ('default', 'e:photo woman and child walking on trail', 3),
                 ('default', 'e:family moment', 4);
               INSERT INTO edges (source_id, target_id, relation, role) VALUES
                 (1, 2, 'took to a workshop', 'person'),
                 (1, 3, 'shared', 'thing'),
                 (1, 4, 'is about', 'thing');"#,
        )
        .unwrap();
        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!((report.from_version, report.to_version), (6, 7));
        let count = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        let one = |sql: &str| -> String { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        // The photo caption and the abstract phrase are gone.
        assert_eq!(count("SELECT COUNT(*) FROM nodes WHERE id IN (3, 4)"), 0);
        assert_eq!(
            count("SELECT COUNT(*) FROM graph_keys WHERE node_id IN (3, 4)"),
            0
        );
        assert_eq!(count("SELECT COUNT(*) FROM edges WHERE source_id = 1"), 1);
        // The relation is from the fixed set; the wording is the label.
        assert_eq!(
            one("SELECT relation || '|' || label FROM edges WHERE source_id = 1"),
            "did|took to a workshop"
        );
        // younger kids → kids → family → Ana.
        let chain = |key: &str| -> i64 {
            count(&format!(
                "SELECT COUNT(*) FROM graph_keys WHERE key = '{key}'"
            ))
        };
        assert_eq!(
            (chain("e:ana child"), chain("e:ana family"), chain("e:ana")),
            (1, 1, 1)
        );
        assert_eq!(count("SELECT COUNT(*) FROM edges WHERE role = 'group'"), 2);
        assert_eq!(count("SELECT COUNT(*) FROM edges WHERE role = 'owner'"), 1);
        // Opening again changes nothing.
        let edges = count("SELECT COUNT(*) FROM edges");
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(count("SELECT COUNT(*) FROM edges"), edges);
    }

    /// v4 → v5: the fact index gains a `questions` column, rebuilt from the
    /// stored facts, and the migration points at `neurolithe enrich` for
    /// facts that have none.
    #[test]
    fn v4_store_migrates_to_v5_questions() {
        let conn = init_db(None as Option<&String>).unwrap();
        prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        conn.execute_batch(
            "DROP TRIGGER nodes_fts_ai; DROP TRIGGER nodes_fts_ad; DROP TRIGGER nodes_fts_au;
             DROP TABLE fts_nodes;
             CREATE VIRTUAL TABLE fts_nodes USING fts5(fact, tags, tokenize = 'porter unicode61 remove_diacritics 2');
             CREATE TRIGGER nodes_fts_ai AFTER INSERT ON nodes BEGIN
                 INSERT INTO fts_nodes(rowid, fact, tags) VALUES (new.id, json_extract(new.payload, '$.fact'), '');
             END;
             UPDATE meta SET value = '4' WHERE key = 'schema_version';
             PRAGMA user_version = 4;",
        )
        .unwrap();
        conn.execute_batch(
            r#"INSERT INTO nodes (tenant_id, payload) VALUES
                 ('default', '{"fact":"Ana is looking at cooking schools","questions":["What are Ana''s plans for the spring?"]}'),
                 ('default', '{"fact":"Ben paints"}');"#,
        )
        .unwrap();

        let report = prepare_store(&conn, StoreKind::Stm, None, &ident("m", 4)).unwrap();
        assert_eq!(
            (report.from_version, report.to_version),
            (4, STM_SCHEMA_VERSION)
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("1 active fact(s)") && w.contains("neurolithe enrich")),
            "{:?}",
            report.warnings
        );
        let hits = |sql: &str| -> i64 { conn.query_row(sql, [], |r| r.get(0)).unwrap() };
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_nodes WHERE fts_nodes MATCH 'spring'"),
            1
        );
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_nodes WHERE fts_nodes MATCH 'questions:plans'"),
            1
        );
        // New rows are indexed with their questions by the new triggers.
        conn.execute(
            r#"INSERT INTO nodes (tenant_id, payload) VALUES ('default', '{"fact":"Cy runs","questions":["Which sport does Cy do?"]}')"#,
            [],
        )
        .unwrap();
        assert_eq!(
            hits("SELECT COUNT(*) FROM fts_nodes WHERE fts_nodes MATCH 'sport'"),
            1
        );
    }

    /// LTM v2 → v3: document bodies are re-indexed with stemming.
    #[test]
    fn ltm_v2_store_gets_stemmed_document_search() {
        let conn = init_db(None as Option<&String>).unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        conn.execute_batch(
            "DROP TRIGGER doc_bodies_ai; DROP TRIGGER doc_bodies_ad; DROP TRIGGER doc_bodies_au;
             DROP TABLE fts_doc_bodies;
             CREATE VIRTUAL TABLE fts_doc_bodies USING fts5(title, body, content='doc_bodies', content_rowid='id');
             INSERT INTO tree_nodes (id, name, kind) VALUES (1, 'Invoice', 'leaf');
             INSERT INTO leaves (tree_node_id, data_id) VALUES (1, 'doc_1');
             INSERT INTO doc_bodies (data_id, title, body) VALUES ('doc_1', 'Invoice', 'Two plumbers repaired the pipes');
             INSERT INTO fts_doc_bodies(fts_doc_bodies) VALUES ('rebuild');
             UPDATE meta SET value = '2' WHERE key = 'schema_version';
             PRAGMA user_version = 2;",
        )
        .unwrap();
        let report = migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        assert_eq!((report.from_version, report.to_version), (2, 4));
        let n: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM fts_doc_bodies WHERE fts_doc_bodies MATCH 'plumber repair pipe'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1);
    }

    /// v3 → v4 adds the result-report table; existing data is untouched.
    #[test]
    fn ltm_v3_store_gets_result_reports() {
        let conn = init_db(None as Option<&String>).unwrap();
        migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        conn.execute_batch(
            "DROP TABLE result_reports;
             INSERT INTO tree_nodes (id, name, kind) VALUES (1, 'Invoice', 'leaf');
             UPDATE meta SET value = '3' WHERE key = 'schema_version';
             PRAGMA user_version = 3;",
        )
        .unwrap();
        let report = migrate_store(&conn, StoreKind::Ltm, None, 4).unwrap();
        assert_eq!((report.from_version, report.to_version), (3, 4));
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert!(table_exists(&conn, "result_reports").unwrap());
        let nodes: i64 = conn
            .query_row("SELECT COUNT(*) FROM tree_nodes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(nodes, 1);
    }
}
