//! SQLite implementation of the LTM knowledge-tree repository.
//!
//! Mirrors `SqliteMemoryRepository`: owns one `rusqlite::Connection` (to the
//! LTM database) and serializes access. Concept-node embeddings go into the
//! `vec_ltm` sqlite-vec index; summaries are kept in `fts_ltm` via triggers.

use crate::domain::ltm::{
    DocumentBody, Leaf, LtmRepository, Provenance, SpineSeed, TreeEdge, TreeNode, TreeNodeKind,
};
use crate::domain::reports::{NewReport, ReportProblem, ReportTool, ResultReport};
use crate::infrastructure::embedding_codec::{as_blob, from_blob};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};

pub struct SqliteLtmRepository {
    conn: Connection,
    /// Keeps the workspace marked "open" (its shared advisory lock) for
    /// exactly as long as this connection lives — i.e. as long as anything
    /// still holds the repository.
    _lease: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

/// Upsert one document body in place (`?1` data_id, `?2` title, `?3` text).
/// `ON CONFLICT DO UPDATE`, never `INSERT OR REPLACE`, whose implicit delete
/// would skip the FTS triggers.
const UPSERT_DOCUMENT_BODY_SQL: &str = "INSERT INTO doc_bodies (data_id, title, body, backfilled)
     VALUES (?1, ?2, ?3, 0)
     ON CONFLICT(data_id) DO UPDATE
     SET title = excluded.title, body = excluded.body, backfilled = 0";

/// Like [`UPSERT_DOCUMENT_BODY_SQL`], but an existing body is only replaced
/// while it is still the v2 migration's stand-in (W3R-7).
const FILL_DOCUMENT_BODY_SQL: &str = "INSERT INTO doc_bodies (data_id, title, body, backfilled)
     VALUES (?1, ?2, ?3, 0)
     ON CONFLICT(data_id) DO UPDATE
     SET title = excluded.title, body = excluded.body, backfilled = 0
     WHERE doc_bodies.backfilled = 1";

impl SqliteLtmRepository {
    pub fn new(conn: Connection) -> Self {
        Self { conn, _lease: None }
    }

    /// Tie a workspace lease to this repository's connection lifetime.
    pub fn with_lease(mut self, lease: std::sync::Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self._lease = Some(lease);
        self
    }

    /// The id of the first node with this exact `name` (used by additive spine
    /// seeding to avoid duplicating a branch/root that already exists).
    fn find_node_by_name(&self, name: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id FROM tree_nodes WHERE name = ?1 ORDER BY id LIMIT 1",
                params![name],
                |r| r.get::<_, i64>(0),
            )
            .optional()?)
    }

    /// The store's `meta` table (present in every prepared store; created
    /// here for a store made by `init_ltm_schema` alone, as in tests).
    fn ensure_meta(&self) -> Result<()> {
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
            [],
        )?;
        Ok(())
    }

    /// The concept (non-leaf) child of `parent_id` named `name`, if any.
    fn child_by_name(&self, parent_id: i64, name: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row(
                "SELECT n.id FROM tree_edges e JOIN tree_nodes n ON n.id = e.child_id
                 WHERE e.parent_id = ?1 AND n.name = ?2 AND n.kind IN ('spine', 'grown')
                 ORDER BY n.id LIMIT 1",
                params![parent_id, name],
                |r| r.get::<_, i64>(0),
            )
            .optional()?)
    }

    /// Map a `tree_nodes` row (id, name, summary, kind, permanent, created_at,
    /// updated_at) to a [`TreeNode`].
    /// The raw connection, for tests that need to shape a store directly.
    #[cfg(test)]
    pub(crate) fn conn_for_tests(&self) -> &Connection {
        &self.conn
    }

    /// Store (or replace) a document's full text for keyword recall. An
    /// upsert in place (`ON CONFLICT DO UPDATE`, never `INSERT OR REPLACE`,
    /// whose implicit delete would skip the FTS triggers).
    fn put_document_body_sql(&self, data_id: &str, title: &str, body: &str) -> Result<()> {
        self.conn
            .execute(UPSERT_DOCUMENT_BODY_SQL, params![data_id, title, body])?;
        Ok(())
    }

    /// Leaf node ids whose document body matches the FTS5 `match_query`,
    /// best (BM25) first, at most `limit`. Bodies without a leaf never match.
    fn search_document_bodies_sql(&self, match_query: &str, limit: usize) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT l.tree_node_id
             FROM fts_doc_bodies f
             JOIN doc_bodies b ON b.id = f.rowid
             JOIN leaves l ON l.data_id = b.data_id
             WHERE fts_doc_bodies MATCH ?1
             ORDER BY f.rank, l.tree_node_id
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![match_query, limit as i64], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
    }

    /// The L2 distance from `embedding` to each of `leaf_ids`' vectors (ids
    /// without a leaf vector are absent from the map).
    fn leaf_distances_sql(
        &self,
        leaf_ids: &[i64],
        embedding: &[f32],
    ) -> Result<std::collections::HashMap<i64, f64>> {
        let query = as_blob(embedding);
        let mut stmt = self.conn.prepare(
            "SELECT node_id, vec_distance_l2(embedding, ?1) FROM vec_leaves WHERE node_id = ?2",
        )?;
        let mut out = std::collections::HashMap::new();
        for id in leaf_ids {
            if let Some(d) = stmt
                .query_row(params![query, id], |r| r.get::<_, f64>(1))
                .optional()?
            {
                out.insert(*id, d);
            }
        }
        Ok(out)
    }

    fn row_to_node(row: &rusqlite::Row) -> rusqlite::Result<TreeNode> {
        let kind_str: String = row.get(3)?;
        let kind = TreeNodeKind::from_db_str(&kind_str).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, e.into())
        })?;
        Ok(TreeNode {
            id: Some(row.get(0)?),
            name: row.get(1)?,
            summary: row.get(2)?,
            kind,
            permanent: row.get(4)?,
            created_at: row.get(5)?,
            updated_at: row.get(6)?,
        })
    }
}

fn table_exists(conn: &rusqlite::Connection, name: &str) -> Result<bool> {
    Ok(conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![name],
            |_| Ok(()),
        )
        .optional()?
        .is_some())
}

/// The `meta` key recording the identity a concept's vector came from.
fn concept_identity_key(node_id: i64) -> String {
    format!("concept_identity:{node_id}")
}

fn concept_definition_key(node_id: i64) -> String {
    format!("concept_definition:{node_id}")
}

impl LtmRepository for SqliteLtmRepository {
    /// Seeds `root`, the inbox, and each configured branch by *path*, creating
    /// only what is missing. Branch summaries are the curated definition of the
    /// concept; startup embeds them (`concepts_missing_embedding`) so placement
    /// has real match targets. Nested paths (`a/b`) create `a` first; a branch
    /// is identified by name **under its parent**, so the same name may appear
    /// in different subtrees.
    fn seed_spine_from(&self, seeds: &[SpineSeed]) -> Result<()> {
        let root = match self.find_node_by_name("root")? {
            Some(id) => id,
            None => self.create_node(
                &TreeNode::new("root", "Root of the knowledge tree.", TreeNodeKind::Spine),
                None,
            )?,
        };

        for seed in seeds {
            let segments = seed.segments();
            let mut parent = root;
            for (i, name) in segments.iter().enumerate() {
                let is_last = i + 1 == segments.len();
                parent = match self.child_by_name(parent, name)? {
                    Some(id) => id,
                    None => {
                        let summary = if is_last {
                            seed.description.as_str()
                        } else {
                            ""
                        };
                        let child = self.create_node(
                            &TreeNode::new(*name, summary, TreeNodeKind::Spine),
                            None,
                        )?;
                        self.add_edge(&TreeEdge::new(parent, child))?;
                        child
                    }
                };
            }
        }

        // The holding area for documents that find no good concept match.
        if self.get_inbox()?.is_none() {
            let inbox = self.create_node(
                &TreeNode::new(
                    "inbox",
                    "Unsorted documents awaiting placement.",
                    TreeNodeKind::Inbox,
                ),
                None,
            )?;
            self.add_edge(&TreeEdge::new(root, inbox))?;
        }

        Ok(())
    }

    fn reset_store(&self) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        // FK-safe order; deleting tree_nodes fires the fts_ltm delete trigger.
        tx.execute("DELETE FROM tree_edges", [])?;
        tx.execute("DELETE FROM vec_ltm", [])?;
        tx.execute("DELETE FROM vec_leaves", [])?;
        tx.execute("DELETE FROM leaves", [])?;
        tx.execute("DELETE FROM doc_bodies", [])?;
        tx.execute("DELETE FROM tree_nodes", [])?;
        if table_exists(&tx, "meta")? {
            tx.execute("DELETE FROM meta WHERE key LIKE 'concept_identity:%'", [])?;
            tx.execute("DELETE FROM meta WHERE key LIKE 'concept_definition:%'", [])?;
            tx.execute("DELETE FROM meta WHERE key LIKE 'growth_draft:%'", [])?;
        }
        tx.commit()?;
        Ok(())
    }

    fn create_node(&self, node: &TreeNode, embedding: Option<&[f32]>) -> Result<i64> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO tree_nodes (name, summary, kind, permanent) VALUES (?1, ?2, ?3, ?4)",
            params![node.name, node.summary, node.kind.as_str(), node.permanent],
        )?;
        let node_id = tx.last_insert_rowid();

        if let Some(embedding) = embedding {
            let embedding_bytes = as_blob(embedding);
            // Concepts and document leaves live in separate vector indexes (see
            // schema): placement searches concepts only, recall searches both.
            let table = if node.kind == TreeNodeKind::Leaf {
                "vec_leaves"
            } else {
                "vec_ltm"
            };
            tx.execute(
                &format!("INSERT INTO {table}(node_id, embedding) VALUES (?1, ?2)"),
                params![node_id, embedding_bytes],
            )?;
        }

        tx.commit()?;
        Ok(node_id)
    }

    fn add_edge(&self, edge: &TreeEdge) -> Result<()> {
        // INSERT OR IGNORE: re-adding the same parent->child pair is a no-op.
        self.conn.execute(
            "INSERT OR IGNORE INTO tree_edges (parent_id, child_id, weight) VALUES (?1, ?2, ?3)",
            params![edge.parent_id, edge.child_id, edge.weight],
        )?;
        Ok(())
    }

    fn create_leaf(&self, leaf: &Leaf) -> Result<()> {
        let provenance_json = serde_json::to_string(&leaf.provenance)?;
        self.conn.execute(
            "INSERT OR REPLACE INTO leaves (tree_node_id, data_id, provenance) VALUES (?1, ?2, ?3)",
            params![leaf.tree_node_id, leaf.data_id, provenance_json],
        )?;
        Ok(())
    }

    fn create_leaf_node(
        &self,
        node: &TreeNode,
        embedding: &[f32],
        data_id: &str,
        provenance: &Provenance,
        parent_id: i64,
        body: Option<&DocumentBody>,
    ) -> Result<i64> {
        let tx = self.conn.unchecked_transaction()?;
        if let Some(body) = body {
            tx.execute(
                UPSERT_DOCUMENT_BODY_SQL,
                params![data_id, body.title, body.text],
            )?;
        }
        tx.execute(
            "INSERT INTO tree_nodes (name, summary, kind, permanent) VALUES (?1, ?2, ?3, ?4)",
            params![
                node.name,
                node.summary,
                TreeNodeKind::Leaf.as_str(),
                node.permanent
            ],
        )?;
        let node_id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO vec_leaves(node_id, embedding) VALUES (?1, ?2)",
            params![node_id, as_blob(embedding)],
        )?;
        let mut provenance = provenance.clone();
        if provenance.ingested_at.is_none() {
            provenance.ingested_at = tx.query_row(
                "SELECT created_at FROM tree_nodes WHERE id = ?1",
                params![node_id],
                |r| r.get(0),
            )?;
        }
        tx.execute(
            "INSERT INTO leaves (tree_node_id, data_id, provenance) VALUES (?1, ?2, ?3)",
            params![node_id, data_id, serde_json::to_string(&provenance)?],
        )?;
        tx.execute(
            "INSERT INTO tree_edges (parent_id, child_id, weight) VALUES (?1, ?2, ?3)",
            params![parent_id, node_id, TreeEdge::new(parent_id, node_id).weight],
        )?;
        tx.commit()?;
        Ok(node_id)
    }

    fn get_node(&self, id: i64) -> Result<Option<TreeNode>> {
        let node = self
            .conn
            .query_row(
                "SELECT id, name, summary, kind, permanent, created_at, updated_at
                 FROM tree_nodes WHERE id = ?1",
                params![id],
                Self::row_to_node,
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other),
            })?;
        Ok(node)
    }

    fn get_children(&self, parent_id: i64) -> Result<Vec<TreeNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at
             FROM tree_nodes n
             JOIN tree_edges e ON n.id = e.child_id
             WHERE e.parent_id = ?1
             ORDER BY n.id",
        )?;
        let rows = stmt.query_map(params![parent_id], Self::row_to_node)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn get_parents(&self, child_id: i64) -> Result<Vec<TreeNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at
             FROM tree_nodes n
             JOIN tree_edges e ON n.id = e.parent_id
             WHERE e.child_id = ?1
             ORDER BY n.id",
        )?;
        let rows = stmt.query_map(params![child_id], Self::row_to_node)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn get_node_by_data_id(&self, data_id: &str) -> Result<Option<TreeNode>> {
        let node = self
            .conn
            .query_row(
                "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at
                 FROM tree_nodes n
                 JOIN leaves l ON n.id = l.tree_node_id
                 WHERE l.data_id = ?1
                 LIMIT 1",
                params![data_id],
                Self::row_to_node,
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other),
            })?;
        Ok(node)
    }

    fn get_nodes_by_data_id(&self, data_id: &str) -> Result<Vec<TreeNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at
             FROM tree_nodes n
             JOIN leaves l ON n.id = l.tree_node_id
             WHERE l.data_id = ?1
             ORDER BY n.id",
        )?;
        let nodes = stmt
            .query_map(params![data_id], Self::row_to_node)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(nodes)
    }

    fn find_similar_concepts(
        &self,
        embedding: &[f32],
        max_distance: f64,
        limit: usize,
    ) -> Result<Vec<(TreeNode, f64)>> {
        let embedding_bytes = as_blob(embedding);

        // Node columns first (mapped by row_to_node), then the vector distance.
        let mut stmt = self.conn.prepare(
            "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at,
                    v.distance
             FROM vec_ltm v
             JOIN tree_nodes n ON n.id = v.node_id
             WHERE v.embedding MATCH ?1 AND k = ?2
               AND n.kind IN ('spine', 'grown')
               AND v.distance <= ?3
             ORDER BY v.distance ASC",
        )?;

        let rows = stmt.query_map(
            params![embedding_bytes, limit as i64, max_distance],
            |row| {
                let node = Self::row_to_node(row)?;
                let distance: f64 = row.get(7)?;
                Ok((node, distance))
            },
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn find_similar_any(
        &self,
        embedding: &[f32],
        max_distance: f64,
        limit: usize,
    ) -> Result<Vec<(TreeNode, f64)>> {
        let embedding_bytes = as_blob(embedding);

        // Search the concept index and the leaf index independently (they are
        // separate vec0 tables), then merge by distance. Each is queried for the
        // full `limit` so a nearer leaf and a nearer concept both get a fair shot.
        let query_index = |table: &str| -> rusqlite::Result<Vec<(TreeNode, f64)>> {
            let sql = format!(
                "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at,
                        v.distance
                 FROM {table} v
                 JOIN tree_nodes n ON n.id = v.node_id
                 WHERE v.embedding MATCH ?1 AND k = ?2
                   AND v.distance <= ?3
                 ORDER BY v.distance ASC"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let rows = stmt.query_map(
                params![embedding_bytes, limit as i64, max_distance],
                |row| {
                    let node = Self::row_to_node(row)?;
                    let distance: f64 = row.get(7)?;
                    Ok((node, distance))
                },
            )?;
            rows.collect()
        };

        let mut merged = query_index("vec_ltm")?;
        merged.extend(query_index("vec_leaves")?);
        merged.sort_by(|a, b| a.1.total_cmp(&b.1));
        merged.truncate(limit);
        Ok(merged)
    }

    fn get_leaf(&self, tree_node_id: i64) -> Result<Option<Leaf>> {
        let mut stmt = self.conn.prepare(
            "SELECT tree_node_id, data_id, provenance FROM leaves WHERE tree_node_id = ?1",
        )?;
        let mut rows = stmt.query(params![tree_node_id])?;
        if let Some(row) = rows.next()? {
            let tree_node_id: i64 = row.get(0)?;
            let data_id: String = row.get(1)?;
            let provenance_json: String = row.get(2)?;
            let provenance: Provenance = serde_json::from_str(&provenance_json)?;
            Ok(Some(Leaf {
                tree_node_id,
                data_id,
                provenance,
            }))
        } else {
            Ok(None)
        }
    }

    fn get_inbox(&self) -> Result<Option<TreeNode>> {
        let node = self
            .conn
            .query_row(
                "SELECT id, name, summary, kind, permanent, created_at, updated_at
                 FROM tree_nodes WHERE kind = 'inbox' ORDER BY id LIMIT 1",
                [],
                Self::row_to_node,
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(other),
            })?;
        Ok(node)
    }

    fn update_summary(&self, node_id: i64, summary: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE tree_nodes SET summary = ?1, updated_at = CURRENT_TIMESTAMP WHERE id = ?2",
            params![summary, node_id],
        )?;
        Ok(())
    }

    fn set_concept_embedding(&self, node_id: i64, embedding: &[f32]) -> Result<()> {
        let embedding_bytes = as_blob(embedding);
        // vec0 rows are replaced by delete-then-insert on the primary key.
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM vec_ltm WHERE node_id = ?1", params![node_id])?;
        tx.execute(
            "INSERT INTO vec_ltm(node_id, embedding) VALUES (?1, ?2)",
            params![node_id, embedding_bytes],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn remove_edge(&self, parent_id: i64, child_id: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM tree_edges WHERE parent_id = ?1 AND child_id = ?2",
            params![parent_id, child_id],
        )?;
        Ok(())
    }

    fn inbox_leaf_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT vl.node_id, vl.embedding
             FROM vec_leaves vl
             JOIN tree_edges e ON e.child_id = vl.node_id
             JOIN tree_nodes p ON p.id = e.parent_id
             WHERE p.kind = 'inbox'",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, blob) = row?;
            out.push((id, from_blob(&blob)?));
        }
        Ok(out)
    }

    fn sample_leaf_embeddings(&self, sample: usize) -> Result<Vec<(i64, String, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT vl.node_id, n.name, vl.embedding
             FROM vec_leaves vl JOIN tree_nodes n ON n.id = vl.node_id
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![sample as i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, title, blob) = row?;
            out.push((id, title, from_blob(&blob)?));
        }
        Ok(out)
    }

    fn spine_node(&self, path: &[&str]) -> Result<Option<i64>> {
        let Some(mut node) = self.find_node_by_name("root")? else {
            return Ok(None);
        };
        for name in path {
            match self.child_by_name(node, name)? {
                Some(id) => node = id,
                None => return Ok(None),
            }
        }
        Ok(Some(node))
    }

    fn concept_identity(&self, node_id: i64) -> Result<Option<String>> {
        self.ensure_meta()?;
        Ok(self
            .conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![concept_identity_key(node_id)],
                |r| r.get::<_, String>(0),
            )
            .optional()?)
    }

    fn set_concept_vector(&self, node_id: i64, embedding: &[f32], identity: &str) -> Result<()> {
        self.ensure_meta()?;
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM vec_ltm WHERE node_id = ?1", params![node_id])?;
        tx.execute(
            "INSERT INTO vec_ltm(node_id, embedding) VALUES (?1, ?2)",
            params![node_id, as_blob(embedding)],
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![concept_identity_key(node_id), identity],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn clear_concept_identities(&self) -> Result<()> {
        self.ensure_meta()?;
        self.conn
            .execute("DELETE FROM meta WHERE key LIKE 'concept_identity:%'", [])?;
        Ok(())
    }

    fn concept_vectors(&self) -> Result<Vec<crate::domain::ltm::ConceptVector>> {
        let mut stmt = self.conn.prepare(
            "SELECT n.id, n.name, n.summary, n.kind, n.permanent, n.created_at, n.updated_at,
                    (SELECT MIN(e.parent_id) FROM tree_edges e WHERE e.child_id = n.id),
                    v.embedding
             FROM tree_nodes n JOIN vec_ltm v ON v.node_id = n.id
             WHERE n.kind IN ('spine', 'grown')
             ORDER BY n.id",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                Self::row_to_node(row)?,
                row.get::<_, Option<i64>>(7)?,
                row.get::<_, Vec<u8>>(8)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (node, parent, blob) = row?;
            out.push((node, parent, from_blob(&blob)?));
        }
        Ok(out)
    }

    fn create_grown_concept(
        &self,
        parent: i64,
        name: &str,
        definition: &str,
        embedding: &[f32],
    ) -> Result<i64> {
        self.ensure_meta()?;
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO tree_nodes (name, summary, kind, permanent) VALUES (?1, '', 'grown', 1)",
            params![name],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO tree_edges (parent_id, child_id) VALUES (?1, ?2)",
            params![parent, id],
        )?;
        tx.execute(
            "INSERT INTO vec_ltm(node_id, embedding) VALUES (?1, ?2)",
            params![id, as_blob(embedding)],
        )?;
        for key in [concept_identity_key(id), concept_definition_key(id)] {
            tx.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                params![key, definition],
            )?;
        }
        tx.commit()?;
        Ok(id)
    }

    fn growth_drafts(&self) -> Result<Vec<(String, String)>> {
        self.ensure_meta()?;
        let mut stmt = self.conn.prepare(
            "SELECT substr(key, 14), value FROM meta WHERE key LIKE 'growth_draft:%' ORDER BY key",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn put_growth_drafts(&self, drafts: &[(String, String)]) -> Result<()> {
        self.ensure_meta()?;
        let tx = self.conn.unchecked_transaction()?;
        for (key, value) in drafts {
            tx.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                params![format!("growth_draft:{key}"), value],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn add_report(
        &self,
        tool: ReportTool,
        problem: ReportProblem,
        report: &NewReport,
    ) -> Result<i64> {
        crate::infrastructure::schema::create_ltm_reports(&self.conn)?;
        self.conn.execute(
            "INSERT INTO result_reports
                 (tool, problem, query, expected, data_id, branch, got, note)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                tool.as_str(),
                problem.as_str(),
                report.query,
                report.expected,
                report.data_id,
                report.branch,
                report.got,
                report.note
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    fn reports(&self, open_only: bool, limit: usize, offset: usize) -> Result<Vec<ResultReport>> {
        crate::infrastructure::schema::create_ltm_reports(&self.conn)?;
        let mut stmt = self.conn.prepare(
            "SELECT id, reported_at, tool, problem, query, expected, data_id, branch, got,
                    note, status, resolved_at, checked_at, passed
             FROM result_reports
             WHERE ?1 = 0 OR status = 'open'
             ORDER BY id DESC LIMIT ?2 OFFSET ?3",
        )?;
        let rows = stmt.query_map(
            params![open_only as i64, limit as i64, offset as i64],
            |r| {
                let tool: String = r.get(2)?;
                let problem: String = r.get(3)?;
                Ok(ResultReport {
                    id: r.get(0)?,
                    reported_at: r.get(1)?,
                    tool: ReportTool::parse(&tool).unwrap_or(ReportTool::QueryMemory),
                    problem: ReportProblem::parse(&problem).unwrap_or(ReportProblem::Wrong),
                    query: r.get(4)?,
                    expected: r.get(5)?,
                    data_id: r.get(6)?,
                    branch: r.get(7)?,
                    got: r.get(8)?,
                    note: r.get(9)?,
                    status: r.get(10)?,
                    resolved_at: r.get(11)?,
                    checked_at: r.get(12)?,
                    passed: r.get::<_, Option<i64>>(13)?.map(|p| p != 0),
                })
            },
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn report_counts(&self) -> Result<(usize, usize)> {
        crate::infrastructure::schema::create_ltm_reports(&self.conn)?;
        Ok(self.conn.query_row(
            "SELECT COALESCE(SUM(status = 'open'), 0), COALESCE(SUM(status <> 'open'), 0)
             FROM result_reports",
            [],
            |r| Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize)),
        )?)
    }

    fn record_report_check(&self, id: i64, passed: bool) -> Result<()> {
        crate::infrastructure::schema::create_ltm_reports(&self.conn)?;
        self.conn.execute(
            "UPDATE result_reports
             SET checked_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), passed = ?2
             WHERE id = ?1",
            params![id, passed as i64],
        )?;
        Ok(())
    }

    fn resolve_report(&self, id: i64) -> Result<bool> {
        crate::infrastructure::schema::create_ltm_reports(&self.conn)?;
        let changed = self.conn.execute(
            "UPDATE result_reports
             SET status = 'resolved',
                 resolved_at = COALESCE(resolved_at, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
             WHERE id = ?1",
            params![id],
        )?;
        Ok(changed > 0)
    }

    fn concept_definitions(&self) -> Result<Vec<(i64, String)>> {
        self.ensure_meta()?;
        let mut stmt = self.conn.prepare(
            "SELECT CAST(substr(key, 20) AS INTEGER), value FROM meta
             WHERE key LIKE 'concept_definition:%' ORDER BY 1",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn single_parent_leaves(&self) -> Result<Vec<(i64, i64, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT vl.node_id, MIN(e.parent_id), vl.embedding
             FROM vec_leaves vl JOIN tree_edges e ON e.child_id = vl.node_id
             GROUP BY vl.node_id
             HAVING COUNT(*) = 1
             ORDER BY vl.node_id",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (leaf, parent, blob) = row?;
            out.push((leaf, parent, from_blob(&blob)?));
        }
        Ok(out)
    }

    fn concepts_missing_embedding(&self) -> Result<Vec<TreeNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, summary, kind, permanent, created_at, updated_at
             FROM tree_nodes
             WHERE kind IN ('spine', 'grown')
               AND id NOT IN (SELECT node_id FROM vec_ltm)
             ORDER BY id",
        )?;
        let rows = stmt.query_map([], Self::row_to_node)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn delete_node(&self, node_id: i64) -> Result<()> {
        self.delete_node_with_summaries(node_id, &[])
    }

    fn delete_node_with_summaries(&self, node_id: i64, summaries: &[(i64, String)]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        // Edges first (FK to tree_nodes), then vector + leaves, then the node
        // itself (fires the fts_ltm delete trigger).
        tx.execute(
            "DELETE FROM tree_edges WHERE parent_id = ?1 OR child_id = ?1",
            params![node_id],
        )?;
        tx.execute("DELETE FROM vec_ltm WHERE node_id = ?1", params![node_id])?;
        tx.execute(
            "DELETE FROM vec_leaves WHERE node_id = ?1",
            params![node_id],
        )?;
        tx.execute(
            "DELETE FROM leaves WHERE tree_node_id = ?1",
            params![node_id],
        )?;
        tx.execute("DELETE FROM tree_nodes WHERE id = ?1", params![node_id])?;
        if table_exists(&tx, "meta")? {
            for key in [
                concept_identity_key(node_id),
                concept_definition_key(node_id),
            ] {
                tx.execute("DELETE FROM meta WHERE key = ?1", params![key])?;
            }
        }
        for (id, summary) in summaries {
            tx.execute(
                "UPDATE tree_nodes SET summary = ?1, updated_at = CURRENT_TIMESTAMP WHERE id = ?2",
                params![summary, id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn get_roots(&self) -> Result<Vec<TreeNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, summary, kind, permanent, created_at, updated_at
             FROM tree_nodes n
             WHERE NOT EXISTS (SELECT 1 FROM tree_edges e WHERE e.child_id = n.id)
             ORDER BY n.id",
        )?;
        let rows = stmt.query_map([], Self::row_to_node)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    fn get_child_leaves(&self, parent_id: i64) -> Result<Vec<Leaf>> {
        let mut stmt = self.conn.prepare(
            "SELECT l.tree_node_id, l.data_id, l.provenance
             FROM leaves l
             JOIN tree_edges e ON l.tree_node_id = e.child_id
             WHERE e.parent_id = ?1
             ORDER BY l.tree_node_id",
        )?;
        let rows = stmt.query_map(params![parent_id], |row| {
            let tree_node_id: i64 = row.get(0)?;
            let data_id: String = row.get(1)?;
            let provenance_json: String = row.get(2)?;
            Ok((tree_node_id, data_id, provenance_json))
        })?;

        let mut leaves = Vec::new();
        for row in rows {
            let (tree_node_id, data_id, provenance_json) = row?;
            let provenance: Provenance = serde_json::from_str(&provenance_json)?;
            leaves.push(Leaf {
                tree_node_id,
                data_id,
                provenance,
            });
        }
        Ok(leaves)
    }

    fn put_document_body(&self, data_id: &str, title: &str, body: &str) -> Result<()> {
        self.put_document_body_sql(data_id, title, body)
    }

    fn fill_document_body(&self, data_id: &str, title: &str, body: &str) -> Result<()> {
        self.conn
            .execute(FILL_DOCUMENT_BODY_SQL, params![data_id, title, body])?;
        Ok(())
    }

    fn document_body(&self, data_id: &str) -> Result<Option<String>> {
        use rusqlite::OptionalExtension;
        Ok(self
            .conn
            .query_row(
                "SELECT body FROM doc_bodies WHERE data_id = ?1",
                params![data_id],
                |r| r.get(0),
            )
            .optional()?)
    }

    fn delete_document_body(&self, data_id: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM doc_bodies WHERE data_id = ?1",
            params![data_id],
        )?;
        Ok(())
    }

    fn search_document_bodies(&self, match_query: &str, limit: usize) -> Result<Vec<i64>> {
        self.search_document_bodies_sql(match_query, limit)
    }

    fn leaf_distances(
        &self,
        leaf_ids: &[i64],
        embedding: &[f32],
    ) -> Result<std::collections::HashMap<i64, f64>> {
        self.leaf_distances_sql(leaf_ids, embedding)
    }

    fn leaf_embeddings(
        &self,
        leaf_ids: &[i64],
    ) -> Result<std::collections::HashMap<i64, Vec<f32>>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT embedding FROM vec_leaves WHERE node_id = ?1")?;
        let mut out = std::collections::HashMap::new();
        for id in leaf_ids {
            if let Some(blob) = stmt
                .query_row(params![id], |r| r.get::<_, Vec<u8>>(0))
                .optional()?
            {
                out.insert(*id, from_blob(&blob)?);
            }
        }
        Ok(out)
    }

    fn ltm_stats(&self) -> Result<crate::domain::ltm::LtmStats> {
        let count =
            |sql: &str| -> rusqlite::Result<i64> { self.conn.query_row(sql, [], |r| r.get(0)) };

        let tree_nodes = count("SELECT COUNT(*) FROM tree_nodes")?;
        let leaves = count("SELECT COUNT(*) FROM tree_nodes WHERE kind = 'leaf'")?;
        let edges = count("SELECT COUNT(*) FROM tree_edges")?;
        let inbox_docs = count(
            "SELECT COUNT(*) FROM tree_edges e
             JOIN tree_nodes p ON e.parent_id = p.id
             JOIN tree_nodes c ON e.child_id = c.id
             WHERE p.kind = 'inbox' AND c.kind = 'leaf'",
        )?;
        let orphan_leaves = count(
            "SELECT COUNT(*) FROM tree_nodes n
             WHERE n.kind = 'leaf'
               AND NOT EXISTS (SELECT 1 FROM tree_edges e WHERE e.child_id = n.id)",
        )?;

        // Longest root-to-node path. Roots are parentless; descend the DAG.
        let max_depth: i64 = self.conn.query_row(
            "WITH RECURSIVE d(id, depth) AS (
                 SELECT id, 0 FROM tree_nodes n
                 WHERE NOT EXISTS (SELECT 1 FROM tree_edges e WHERE e.child_id = n.id)
                 UNION ALL
                 SELECT e.child_id, d.depth + 1 FROM d JOIN tree_edges e ON e.parent_id = d.id
             )
             SELECT COALESCE(MAX(depth), 0) FROM d",
            [],
            |r| r.get(0),
        )?;

        Ok(crate::domain::ltm::LtmStats {
            tree_nodes,
            leaves,
            edges,
            inbox_docs,
            orphan_leaves,
            max_depth,
            db_size_bytes: crate::infrastructure::database::db_size_bytes(&self.conn)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::ltm::Provenance;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::schema::init_ltm_schema;

    const DIM: usize = 4;

    fn setup() -> SqliteLtmRepository {
        let conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&conn, DIM).unwrap();
        SqliteLtmRepository::new(conn)
    }

    /// A filed leaf (the way placement files one), for the body tests.
    fn file_leaf(repo: &SqliteLtmRepository, data_id: &str, emb: [f32; DIM]) -> i64 {
        let parent = repo
            .create_node(&TreeNode::new("p", "", TreeNodeKind::Spine), None)
            .unwrap();
        repo.create_leaf_node(
            &TreeNode::new(data_id, "short summary", TreeNodeKind::Leaf),
            &emb,
            data_id,
            &Provenance {
                source: "test".into(),
                ingested_at: None,
                confidence: 1.0,
            },
            parent,
            None,
        )
        .unwrap()
    }

    /// E2: a document's full body is searchable by keyword and maps back to
    /// its leaf node(s), best match first; a store reset forgets the bodies.
    #[test]
    fn test_document_bodies_search_to_leaves() {
        let repo = setup();
        let a = file_leaf(&repo, "doc_a", [1.0, 0.0, 0.0, 0.0]);
        let b = file_leaf(&repo, "doc_b", [0.0, 1.0, 0.0, 0.0]);
        let filler = "lorem ipsum dolor sit amet ".repeat(80);
        repo.put_document_body("doc_a", "Lease", &format!("{filler} the lighthouse keeper"))
            .unwrap();
        repo.put_document_body(
            "doc_b",
            "Notes",
            "lighthouse lighthouse lighthouse and the keeper",
        )
        .unwrap();
        // An orphan body (no leaf) never surfaces.
        repo.put_document_body("doc_orphan", "", "lighthouse")
            .unwrap();

        let hits = repo.search_document_bodies("\"lighthouse\"", 10).unwrap();
        assert_eq!(hits, vec![b, a], "denser match first, orphan excluded");
        assert!(
            repo.search_document_bodies("\"windmill\"", 10)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            repo.search_document_bodies("\"lighthouse\"", 1).unwrap(),
            vec![b]
        );

        // Exact L2 distances for chosen leaves (and none for unknown ids).
        let d = repo
            .leaf_distances(&[a, b, 9999], &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(d.len(), 2);
        assert!(d[&a].abs() < 1e-6);
        assert!((d[&b] - std::f64::consts::SQRT_2).abs() < 1e-5);

        repo.reset_store().unwrap();
        let left: i64 = repo
            .conn
            .query_row("SELECT COUNT(*) FROM doc_bodies", [], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 0, "reset forgets bodies, orphans too");
    }

    /// A node can sit under several parents (DAG), and children/parents read
    /// back correctly from either direction.
    #[test]
    fn test_node_with_two_parents() {
        let repo = setup();

        let p1 = repo
            .create_node(&TreeNode::new("job", "", TreeNodeKind::Spine), None)
            .unwrap();
        let p2 = repo
            .create_node(
                &TreeNode::new("self-improvement", "", TreeNodeKind::Spine),
                None,
            )
            .unwrap();
        let child = repo
            .create_node(&TreeNode::new("leadership", "", TreeNodeKind::Grown), None)
            .unwrap();

        repo.add_edge(&TreeEdge::new(p1, child)).unwrap();
        repo.add_edge(&TreeEdge::new(p2, child)).unwrap();
        // Re-adding an existing edge is a no-op.
        repo.add_edge(&TreeEdge::new(p1, child)).unwrap();

        let parents = repo.get_parents(child).unwrap();
        assert_eq!(parents.len(), 2, "child has two parents");
        let parent_names: Vec<_> = parents.iter().map(|n| n.name.as_str()).collect();
        assert!(parent_names.contains(&"job"));
        assert!(parent_names.contains(&"self-improvement"));

        let p1_children = repo.get_children(p1).unwrap();
        assert_eq!(p1_children.len(), 1);
        assert_eq!(p1_children[0].name, "leadership");
        assert_eq!(p1_children[0].kind, TreeNodeKind::Grown);
    }

    /// A leaf links a tree node to a `dataId`, found via get-by-dataId with its
    /// provenance round-tripped.
    #[test]
    fn test_leaf_links_to_data_id() {
        let repo = setup();

        let leaf_node = repo
            .create_node(
                &TreeNode::new(
                    "2019 insurance letter",
                    "health insurance",
                    TreeNodeKind::Leaf,
                ),
                Some(&[0.1_f32; DIM]),
            )
            .unwrap();

        repo.create_leaf(&Leaf {
            tree_node_id: leaf_node,
            data_id: "doc_01HX".into(),
            provenance: Provenance {
                source: "scanner".into(),
                ingested_at: Some("2026-06-28T00:00:00Z".into()),
                confidence: 0.9,
            },
        })
        .unwrap();

        let found = repo.get_node_by_data_id("doc_01HX").unwrap();
        assert!(found.is_some(), "leaf is found by dataId");
        let found = found.unwrap();
        assert_eq!(found.id, Some(leaf_node));
        assert_eq!(found.kind, TreeNodeKind::Leaf);

        // An unknown dataId yields nothing.
        assert!(repo.get_node_by_data_id("doc_missing").unwrap().is_none());
    }

    /// `init_ltm_schema` is safe to run repeatedly (idempotent migrations).
    #[test]
    fn test_schema_idempotent() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_ltm_schema(&conn, DIM).unwrap();
        // A second run must not error (CREATE ... IF NOT EXISTS / triggers).
        init_ltm_schema(&conn, DIM).unwrap();

        let tables: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        for t in [
            "tree_nodes",
            "tree_edges",
            "leaves",
            "vec_ltm",
            "vec_leaves",
            "fts_ltm",
        ] {
            assert!(tables.contains(&t.to_string()), "{t} should exist");
        }
    }

    /// The default spine is generic: root → notes, documents, inbox — no
    /// personal-life branches. Re-seeding creates no duplicates.
    #[test]
    fn test_spine_seeded_once() {
        let repo = setup();

        repo.seed_spine().unwrap();
        let count = |repo: &SqliteLtmRepository| -> i64 {
            repo.conn
                .query_row("SELECT COUNT(*) FROM tree_nodes", [], |r| r.get(0))
                .unwrap()
        };
        // root + notes + documents + inbox.
        assert_eq!(count(&repo), 4);

        repo.seed_spine().unwrap();
        assert_eq!(count(&repo), 4, "re-seed creates no duplicates");

        let root = repo
            .find_node_by_name("root")
            .unwrap()
            .expect("root exists");
        let mut names: Vec<String> = repo
            .get_children(root)
            .unwrap()
            .into_iter()
            .map(|n| n.name)
            .collect();
        names.sort();
        assert_eq!(names, vec!["documents", "inbox", "notes"]);
        for legacy in ["job", "health", "family", "investment"] {
            assert!(
                repo.find_node_by_name(legacy).unwrap().is_none(),
                "{legacy}"
            );
        }
    }

    /// A configured spine seeds nested paths (creating intermediate branches),
    /// keeps descriptions on the leaf segment, and is additive: an older tree
    /// keeps its branches and reuses its root and inbox.
    #[test]
    fn test_seed_spine_from_config_is_nested_and_additive() {
        let repo = setup();
        let root = repo
            .create_node(&TreeNode::new("root", "root", TreeNodeKind::Spine), None)
            .unwrap();
        let job = repo
            .create_node(&TreeNode::new("job", "work", TreeNodeKind::Spine), None)
            .unwrap();
        repo.add_edge(&TreeEdge::new(root, job)).unwrap();
        let inbox = repo
            .create_node(&TreeNode::new("inbox", "", TreeNodeKind::Inbox), None)
            .unwrap();
        repo.add_edge(&TreeEdge::new(root, inbox)).unwrap();

        let seeds = vec![
            SpineSeed::new("work/projects", "Active projects."),
            SpineSeed::new(" work / clients ", "Client accounts."),
            SpineSeed::new("reading", "Books and papers."),
        ];
        repo.seed_spine_from(&seeds).unwrap();
        repo.seed_spine_from(&seeds).unwrap(); // idempotent

        assert_eq!(repo.find_node_by_name("root").unwrap(), Some(root));
        let mut top: Vec<String> = repo
            .get_children(root)
            .unwrap()
            .into_iter()
            .map(|n| n.name)
            .collect();
        top.sort();
        assert_eq!(top, vec!["inbox", "job", "reading", "work"]);

        let work = repo.find_node_by_name("work").unwrap().unwrap();
        let mut sub: Vec<(String, String)> = repo
            .get_children(work)
            .unwrap()
            .into_iter()
            .map(|n| (n.name, n.summary))
            .collect();
        sub.sort();
        assert_eq!(
            sub,
            vec![
                ("clients".to_string(), "Client accounts.".to_string()),
                ("projects".to_string(), "Active projects.".to_string()),
            ]
        );
    }

    /// Concept embeddings can be set and are then no longer reported as missing;
    /// leaves are never treated as placement concepts.
    #[test]
    fn test_concept_embedding_set_and_missing_report() {
        let repo = setup();
        let job = repo
            .create_node(&TreeNode::new("job", "work", TreeNodeKind::Spine), None)
            .unwrap();
        let grown = repo
            .create_node(
                &TreeNode::new("metro", "project", TreeNodeKind::Grown),
                None,
            )
            .unwrap();
        // A leaf with an embedding must never appear in the concept-missing list.
        repo.create_node(
            &TreeNode::new("doc", "a document", TreeNodeKind::Leaf),
            Some(&[0.1_f32; DIM]),
        )
        .unwrap();

        let missing: Vec<_> = repo
            .concepts_missing_embedding()
            .unwrap()
            .into_iter()
            .map(|n| n.id.unwrap())
            .collect();
        assert!(missing.contains(&job) && missing.contains(&grown));
        assert_eq!(missing.len(), 2, "only the two un-embedded concepts");

        repo.set_concept_embedding(job, &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        // Replacing is allowed (delete-then-insert on the vec0 key).
        repo.set_concept_embedding(job, &[0.0, 1.0, 0.0, 0.0])
            .unwrap();

        let still_missing = repo.concepts_missing_embedding().unwrap();
        assert_eq!(still_missing.len(), 1, "job now embedded");
        assert_eq!(still_missing[0].id, Some(grown));

        // The embedded concept is now a live placement target.
        let hit = repo
            .find_similar_concepts(&[0.0, 1.0, 0.0, 0.0], 0.1, 1)
            .unwrap();
        assert_eq!(hit[0].0.id, Some(job));
    }
}
