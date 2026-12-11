//! Recall: hybrid vector + keyword search, the 1-hop graph expansion around
//! direct hits, and the nearest-neighbour lookup the conflict resolver uses
//! for dedup.

use super::graph::boost_relevance;
use super::vector_index::knn_k;
use crate::domain::graph::PERIOD_KIND;
use crate::domain::models::{
    ENTITY_KIND, MemoryConnection, MemoryNode, MemoryResult, RecallOptions, SOURCE_DIALOGUE,
    TenantId, TimeFilter,
};
use crate::domain::ranking::{fts_match_query, leg_depth};
use crate::domain::tuning::Ranking;
use crate::infrastructure::embedding_codec::as_blob;
use anyhow::Result;
use rusqlite::types::ToSql;
use rusqlite::{Connection, params};

/// The `nodes` columns [`row_to_node`] maps, in order.
pub(super) const NODE_COLUMNS: &str = "n.id, n.tenant_id, n.source_episode_id, n.payload, n.status, n.ccl, \
     n.is_explicit, n.support_count, n.relevance_score, n.context_key";

/// Map the first ten columns of a row selected with [`NODE_COLUMNS`] to a
/// [`MemoryNode`]. An unparseable payload reads as JSON `null`.
pub(super) fn row_to_node(row: &rusqlite::Row) -> rusqlite::Result<MemoryNode> {
    let payload_str: String = row.get(3)?;
    Ok(MemoryNode {
        id: Some(row.get(0)?),
        tenant_id: TenantId(row.get(1)?),
        source_episode_id: row.get::<_, Option<i64>>(2)?,
        payload: serde_json::from_str(&payload_str).unwrap_or(serde_json::Value::Null),
        status: row.get(4)?,
        ccl: row.get(5)?,
        is_explicit: row.get(6)?,
        support_count: row.get(7)?,
        relevance_score: row.get(8)?,
        context_key: row.get(9)?,
    })
}

/// The document facts for `data_id` (see [`super::graph::DOCUMENT_FACT`]), any
/// status, oldest first.
pub(super) fn find_document_nodes(conn: &Connection, data_id: &str) -> Result<Vec<MemoryNode>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {NODE_COLUMNS} FROM nodes n WHERE {} ORDER BY n.id",
        super::graph::DOCUMENT_FACT
    ))?;
    let rows = stmt.query_map(params![data_id], row_to_node)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// The string at `key` in a JSON payload, if present.
fn payload_str(payload: &serde_json::Value, key: &str) -> Option<String> {
    payload
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// SQL condition (on alias `a`) that a node is not a graph node: an entity
/// (see [`ENTITY_KIND`]) or a period (`domain::graph::PERIOD_KIND`). Guarded
/// by `json_valid`, so a malformed legacy payload can't fail a search.
fn not_entity(a: &str) -> String {
    format!(
        "IFNULL((CASE WHEN json_valid({a}.payload) THEN json_extract({a}.payload, '$.kind') END), '') \
         NOT IN ('{ENTITY_KIND}', '{PERIOD_KIND}')"
    )
}

/// Visibility of a candidate node `rn`: this tenant, active, not an entity
/// (entities are graph anchors, not facts: they appear in `connections`), in
/// the CCL layers `:ccl` (a JSON array; NULL = any layer) and inside the time
/// window `:after`/`:before` (NULL = open). Applied inside each leg, before
/// its ranks are assigned, so rows the caller can't see never take a rank.
fn node_visible() -> String {
    format!(
        "rn.tenant_id = :tenant AND rn.status = 'active' AND {}
      AND (:ccl IS NULL OR rn.ccl IN (SELECT value FROM json_each(:ccl)))
      AND (rn.created_at >= :after OR :after IS NULL)
      AND (rn.created_at <= :before OR :before IS NULL)",
        not_entity("rn")
    )
}

/// Visibility of a candidate episode `rn` (a dialogue turn): this tenant, in
/// the layers `:ccl`, and said inside the time window (when it was said if
/// the caller reported it, else when it was stored).
const EPISODE_VISIBLE: &str = "rn.tenant_id = :tenant
      AND (:ccl IS NULL OR rn.ccl IN (SELECT value FROM json_each(:ccl)))
      AND (COALESCE(rn.occurred_at, rn.created_at) >= :after OR :after IS NULL)
      AND (COALESCE(rn.occurred_at, rn.created_at) <= :before OR :before IS NULL)";

/// What a fused search runs over: facts (`nodes`) or dialogue turns
/// (`episodes`), each with its vector and keyword index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Target {
    Nodes,
    Episodes,
}

impl Target {
    fn rows(self) -> &'static str {
        match self {
            Target::Nodes => "nodes",
            Target::Episodes => "episodes",
        }
    }
    fn vec_table(self) -> &'static str {
        match self {
            Target::Nodes => "vec_nodes",
            Target::Episodes => "vec_episodes",
        }
    }
    fn fts_table(self) -> &'static str {
        match self {
            Target::Nodes => "fts_nodes",
            Target::Episodes => "fts_episodes",
        }
    }
    fn visible(self) -> String {
        match self {
            Target::Nodes => node_visible(),
            Target::Episodes => EPISODE_VISIBLE.to_string(),
        }
    }
}

/// SQL for the vector distance from `:embedding` to the row `id` of
/// `target` (NULL when it has no vector).
fn distance_sql(target: Target, id: &str) -> String {
    format!(
        "(SELECT vec_distance_l2(v.embedding, :embedding) FROM {} v WHERE v.node_id = {id})",
        target.vec_table()
    )
}

/// The fused direct hits as CTEs ending in
/// `fused(node_id, fused_score, vector_rank, keyword_rank, distance)`, best
/// first, at most `:limit` rows. Reciprocal rank fusion: the vector leg (the
/// `:knn_k` nearest by sqlite-vec distance) and the keyword leg (FTS5 BM25
/// over `:fts`) each rank their visible candidates, cut at `:leg_k`; a row
/// scores `Σ weight / (:rrf_k + rank)` over the legs it is in (`:w_vec`,
/// `:w_kw`): the same fusion as [`crate::domain::ranking::rrf_fuse`], ties
/// included (better vector rank, then better keyword rank; id last, so
/// results are deterministic). A leg left out of `legs` is not run and takes
/// no parameters: no `:knn_k` without the vector leg, no `:fts` without the
/// keyword leg (see [`Legs`]). With `legs.cutoff`, a candidate farther than
/// `:max_d` from `:embedding` is not visible to either leg. `distance` is
/// the vector leg's distance (NULL for a keyword-only hit).
///
/// Both raw legs are MATERIALIZED: a lone vec0 KNN select would otherwise be
/// flattened into the outer query, handing it an ORDER BY that vec0 rejects
/// (P3-2). Each leg then reads its hits' rows with a CROSS JOIN, which in
/// SQLite fixes the hits as the outer loop: the rows are fetched by primary
/// key, rather than the planner walking every row of the tenant by index
/// and probing the hits.
pub(super) fn fused_hits_sql(legs: Legs) -> String {
    fused_hits_sql_for(Target::Nodes, legs)
}

pub(super) fn fused_hits_sql_for(target: Target, legs: Legs) -> String {
    let (rows, vec_table, fts_table, visible) = (
        target.rows(),
        target.vec_table(),
        target.fts_table(),
        target.visible(),
    );
    let vector_leg = if legs.vector {
        let cut = if legs.cutoff {
            " AND knn.distance <= :max_d"
        } else {
            ""
        };
        format!(
            "knn AS MATERIALIZED (
                SELECT node_id, distance FROM {vec_table} WHERE embedding MATCH :embedding AND k = :knn_k
            ),
            vector_leg AS (
                SELECT knn.node_id, knn.distance,
                       ROW_NUMBER() OVER (ORDER BY knn.distance, knn.node_id) AS leg_rank
                FROM knn CROSS JOIN {rows} rn ON rn.id = knn.node_id
                WHERE {visible}{cut}
                ORDER BY leg_rank LIMIT :leg_k
            )"
        )
    } else {
        "vector_leg AS (SELECT NULL AS node_id, NULL AS distance, NULL AS leg_rank WHERE 0)"
            .to_string()
    };
    let keyword_leg = if legs.keyword {
        let cut = if legs.cutoff {
            format!(" AND {} <= :max_d", distance_sql(target, "h.node_id"))
        } else {
            String::new()
        };
        format!(
            "keyword_hits AS MATERIALIZED (
                SELECT rowid AS node_id, rank AS bm25 FROM {fts_table} WHERE {fts_table} MATCH :fts
            ),
            keyword_leg AS (
                SELECT h.node_id, ROW_NUMBER() OVER (ORDER BY h.bm25, h.node_id) AS leg_rank
                FROM keyword_hits h CROSS JOIN {rows} rn ON rn.id = h.node_id
                WHERE {visible}{cut}
                ORDER BY leg_rank LIMIT :leg_k
            )"
        )
    } else {
        "keyword_leg AS (SELECT NULL AS node_id, NULL AS leg_rank WHERE 0)".to_string()
    };
    let graph_leg = if legs.graph {
        let cut = if legs.cutoff {
            format!(" AND {} <= :max_d", distance_sql(target, "h.node_id"))
        } else {
            String::new()
        };
        format!(
            "graph_seeds AS (
                SELECT CAST(json_extract(value, '$[0]') AS INTEGER) AS sid,
                       json_extract(value, '$[1]') AS sw
                FROM json_each(:graph_seeds)
            ),
            graph_links AS (
                SELECT DISTINCT e.source_id AS node_id, s.sid, s.sw
                FROM graph_seeds s JOIN edges e ON e.target_id = s.sid
                WHERE (:ccl IS NULL OR e.ccl IN (SELECT value FROM json_each(:ccl)))
            ),
            graph_hits AS MATERIALIZED (
                SELECT node_id, SUM(sw) AS gscore FROM graph_links GROUP BY node_id
            ),
            graph_leg AS (
                SELECT h.node_id, h.gscore,
                       ROW_NUMBER() OVER (
                           ORDER BY h.gscore DESC, {dist} NULLS LAST, h.node_id
                       ) AS leg_rank
                FROM graph_hits h CROSS JOIN {rows} rn ON rn.id = h.node_id
                WHERE {visible}{cut}
                ORDER BY leg_rank LIMIT :leg_k
            )",
            dist = distance_sql(target, "h.node_id"),
        )
    } else {
        "graph_leg AS (SELECT NULL AS node_id, NULL AS gscore, NULL AS leg_rank WHERE 0)"
            .to_string()
    };
    let category_leg = if legs.category {
        let cut = if legs.cutoff {
            format!(" AND {} <= :max_d", distance_sql(target, "h.node_id"))
        } else {
            String::new()
        };
        format!(
            "category_subjects AS (
                SELECT CAST(value AS INTEGER) AS sid FROM json_each(:cat_subjects)
            ),
            category_hits AS MATERIALIZED (
                SELECT DISTINCT e.source_id AS node_id
                FROM category_subjects s JOIN edges e ON e.target_id = s.sid
                WHERE (:ccl IS NULL OR e.ccl IN (SELECT value FROM json_each(:ccl)))
            ),
            category_leg AS (
                SELECT h.node_id,
                       ROW_NUMBER() OVER (
                           ORDER BY (SELECT vec_distance_l2(v.embedding, :cat_embedding)
                                     FROM {vec} v WHERE v.node_id = h.node_id) NULLS LAST,
                                    h.node_id
                       ) AS leg_rank
                FROM category_hits h CROSS JOIN {rows} rn ON rn.id = h.node_id
                WHERE {visible}{cut}
                ORDER BY leg_rank LIMIT :leg_k
            )",
            vec = target.vec_table(),
        )
    } else {
        "category_leg AS (SELECT NULL AS node_id, NULL AS leg_rank WHERE 0)".to_string()
    };
    let title_leg = if legs.title {
        let cut = if legs.cutoff {
            format!(" AND {} <= :max_d", distance_sql(target, "h.node_id"))
        } else {
            String::new()
        };
        format!(
            "title_hits AS MATERIALIZED (
                SELECT CAST(value AS INTEGER) AS node_id, CAST(key AS INTEGER) AS pos
                FROM json_each(:title_hits)
            ),
            title_leg AS (
                SELECT h.node_id, ROW_NUMBER() OVER (ORDER BY h.pos) AS leg_rank
                FROM title_hits h CROSS JOIN {rows} rn ON rn.id = h.node_id
                WHERE {visible}{cut}
                ORDER BY leg_rank LIMIT :leg_k
            )"
        )
    } else {
        "title_leg AS (SELECT NULL AS node_id, NULL AS leg_rank WHERE 0)".to_string()
    };
    format!(
        "
            WITH {vector_leg},
            {keyword_leg},
            {graph_leg},
            {category_leg},
            {title_leg},
            fused AS (
                SELECT node_id, SUM(score) AS fused_score,
                       MIN(vector_rank) AS vector_rank, MIN(keyword_rank) AS keyword_rank,
                       MIN(distance) AS distance
                FROM (
                    SELECT node_id, :w_vec / (:rrf_k + leg_rank) AS score,
                           leg_rank AS vector_rank, NULL AS keyword_rank, distance
                    FROM vector_leg
                    UNION ALL
                    SELECT node_id, :w_kw / (:rrf_k + leg_rank) AS score,
                           NULL AS vector_rank, leg_rank AS keyword_rank, NULL AS distance
                    FROM keyword_leg
                    UNION ALL
                    SELECT node_id, :w_graph * MIN(gscore, 1.0) / (:rrf_k + leg_rank) AS score,
                           NULL AS vector_rank, NULL AS keyword_rank, NULL AS distance
                    FROM graph_leg
                    UNION ALL
                    SELECT node_id, :w_cat / (:rrf_k + leg_rank) AS score,
                           NULL AS vector_rank, NULL AS keyword_rank, NULL AS distance
                    FROM category_leg
                    UNION ALL
                    SELECT node_id, :w_title / (:rrf_k + leg_rank) AS score,
                           NULL AS vector_rank, NULL AS keyword_rank, NULL AS distance
                    FROM title_leg
                )
                GROUP BY node_id
                ORDER BY fused_score DESC, vector_rank NULLS LAST, keyword_rank NULLS LAST, node_id
                LIMIT :limit
            )"
    )
}

/// Which legs a search runs, and what it does with vector distances. A leg
/// with weight 0 is not run at all, so its candidates can't take result
/// slots with a zero score (W3R-4; LTM recall does the same); nor is the
/// keyword leg when the query has no searchable terms. Validation keeps at
/// least one weight above 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Legs {
    pub(super) vector: bool,
    pub(super) keyword: bool,
    /// Drop candidates farther than `:max_d` from the query.
    pub(super) cutoff: bool,
    /// Report each hit's vector distance (keyword-only hits included).
    pub(super) distance: bool,
    /// Run the graph leg over `:graph_seeds` (see [`super::graph_leg`]).
    pub(super) graph: bool,
    /// Run the category leg over `:cat_subjects` and `:cat_embedding` (see
    /// `domain::category`).
    pub(super) category: bool,
    /// Run the title leg over `:title_hits` (see `domain::title`).
    pub(super) title: bool,
}

impl Legs {
    /// Whether the SQL reads `:embedding`.
    fn needs_embedding(&self) -> bool {
        self.vector || self.cutoff || self.distance || self.graph
    }
}

/// The parameters of [`fused_hits_sql`] for one search, owned so a caller
/// can add its own and bind them all by name.
#[derive(Clone)]
struct FusedParams {
    legs: Legs,
    embedding: Vec<u8>,
    fts: Option<String>,
    tenant: String,
    ccl: Option<String>,
    after: Option<String>,
    before: Option<String>,
    limit: i64,
    leg_k: i64,
    knn_k: i64,
    rrf_k: f64,
    w_vec: f64,
    w_kw: f64,
    max_d: Option<f64>,
    /// `[[node id, weight], …]` as JSON, when the graph leg runs.
    graph_seeds: String,
    w_graph: f64,
    /// `[node id, …]` as JSON, when the category leg runs.
    cat_subjects: String,
    cat_embedding: Vec<u8>,
    w_cat: f64,
    /// `[node id, …]` best first as JSON, when the title leg runs.
    title_hits: String,
    w_title: f64,
}

impl FusedParams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ranking: &Ranking,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        ccl: Option<String>,
        time_filter: &TimeFilter,
        limit: usize,
        opts: &RecallOptions,
    ) -> Self {
        let leg_k = leg_depth(limit, ranking);
        let fts = fts_match_query(query_text, ranking.fts_stopwords)
            .filter(|_| ranking.keyword_weight > 0.0);
        Self {
            legs: Legs {
                vector: ranking.vector_weight > 0.0,
                keyword: fts.is_some(),
                cutoff: opts.max_distance.is_some(),
                distance: opts.reports_distance(ranking),
                graph: false,
                category: false,
                title: false,
            },
            embedding: as_blob(query_embedding).to_vec(),
            fts,
            tenant: tenant_id.0.clone(),
            ccl,
            after: time_filter.after.clone(),
            before: time_filter.before.clone(),
            limit: limit as i64,
            leg_k: leg_k as i64,
            knn_k: knn_k(leg_k),
            rrf_k: ranking.rrf_k,
            w_vec: ranking.vector_weight,
            w_kw: ranking.keyword_weight,
            max_d: opts.max_distance,
            graph_seeds: String::from("[]"),
            w_graph: 0.0,
            cat_subjects: String::from("[]"),
            cat_embedding: Vec::new(),
            w_cat: 0.0,
            title_hits: String::from("[]"),
            w_title: 0.0,
        }
    }

    /// Run the graph leg from `seeds` at weight `w` (nothing to do without
    /// seeds or weight).
    fn with_graph(&mut self, seeds: &[(i64, f64)], w: f64) {
        if seeds.is_empty() || w <= 0.0 {
            return;
        }
        self.legs.graph = true;
        self.w_graph = w;
        self.graph_seeds = serde_json::to_string(
            &seeds
                .iter()
                .map(|(id, sw)| serde_json::json!([id, sw]))
                .collect::<Vec<_>>(),
        )
        .unwrap_or_else(|_| "[]".into());
    }

    /// Run the category leg over `subjects`' facts, ranked by closeness to
    /// `embedding`, at weight `w` (nothing to do without subjects or
    /// weight).
    fn with_category(&mut self, subjects: &[i64], embedding: &[f32], w: f64) {
        if subjects.is_empty() || w <= 0.0 || embedding.is_empty() {
            return;
        }
        self.legs.category = true;
        self.w_cat = w;
        self.cat_embedding = as_blob(embedding).to_vec();
        self.cat_subjects = serde_json::to_string(subjects).unwrap_or_else(|_| "[]".into());
    }

    /// Run the title leg over `hits` (best first) at weight `w` (nothing to
    /// do without hits or weight).
    fn with_title(&mut self, hits: &[i64], w: f64) {
        if hits.is_empty() || w <= 0.0 {
            return;
        }
        self.legs.title = true;
        self.w_title = w;
        self.title_hits = serde_json::to_string(hits).unwrap_or_else(|_| "[]".into());
    }

    /// Whether there is anything to rank (at least one leg runs).
    fn any_leg(&self) -> bool {
        self.legs.vector || self.legs.keyword
    }

    /// Named bindings for every parameter the SQL uses, given [`Self::legs`].
    /// Only valid when [`Self::any_leg`].
    fn bindings(&self) -> Vec<(&str, &dyn ToSql)> {
        let mut out: Vec<(&str, &dyn ToSql)> = vec![
            (":tenant", &self.tenant),
            (":ccl", &self.ccl),
            (":after", &self.after),
            (":before", &self.before),
            (":limit", &self.limit),
            (":leg_k", &self.leg_k),
            (":rrf_k", &self.rrf_k),
            (":w_vec", &self.w_vec),
            (":w_kw", &self.w_kw),
        ];
        if self.legs.needs_embedding() {
            out.push((":embedding", &self.embedding));
        }
        if self.legs.vector {
            out.push((":knn_k", &self.knn_k));
        }
        if let Some(fts) = &self.fts {
            out.push((":fts", fts));
        }
        if self.legs.cutoff {
            out.push((":max_d", &self.max_d));
        }
        out.push((":w_graph", &self.w_graph));
        if self.legs.graph {
            out.push((":graph_seeds", &self.graph_seeds));
        }
        out.push((":w_cat", &self.w_cat));
        if self.legs.category {
            out.push((":cat_subjects", &self.cat_subjects));
            out.push((":cat_embedding", &self.cat_embedding));
        }
        out.push((":w_title", &self.w_title));
        if self.legs.title {
            out.push((":title_hits", &self.title_hits));
        }
        out
    }
}

impl RecallOptions {
    /// Whether hits carry their vector distance: asked for, implied by a
    /// cutoff, or on for every search with `include_scores`.
    fn reports_distance(&self, ranking: &Ranking) -> bool {
        self.with_distance || self.max_distance.is_some() || ranking.include_scores
    }
}

/// The distance column of an outer query over `fused rm` for `target`: the
/// vector leg's distance, else (keyword-only hit) computed from the row's
/// stored vector. NULL when distances aren't reported.
fn reported_distance(target: Target, legs: Legs) -> String {
    if legs.distance {
        format!(
            "COALESCE(rm.distance, {})",
            distance_sql(target, "rm.node_id")
        )
    } else {
        "NULL".to_string()
    }
}

pub(super) fn hybrid_search(
    conn: &Connection,
    ranking: &Ranking,
    query_text: &str,
    query_embedding: &[f32],
    tenant_id: &TenantId,
    limit: usize,
) -> Result<Vec<MemoryNode>> {
    let p = FusedParams::new(
        ranking,
        query_text,
        query_embedding,
        tenant_id,
        None,
        &TimeFilter::default(),
        limit,
        &RecallOptions::default(),
    );
    if !p.any_leg() {
        return Ok(Vec::new());
    }
    let query = format!(
        "{}
            SELECT {NODE_COLUMNS}
            FROM fused rm JOIN nodes n ON n.id = rm.node_id
            ORDER BY rm.fused_score DESC, rm.vector_rank NULLS LAST, rm.keyword_rank NULLS LAST, n.id",
        fused_hits_sql(p.legs)
    );
    let mut stmt = conn.prepare(&query)?;
    let nodes = stmt
        .query_map(p.bindings().as_slice(), row_to_node)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(nodes)
}

/// The hybrid + graph + temporal recall query (blueprint section 2.5): the
/// fused direct hits of [`fused_hits_sql`] plus their 1-hop graph neighbours
/// (edges valid in the time window, in the requested layers). Direct hits
/// come first by fused score, then the neighbours by relevance. Columns: id,
/// payload, ccl, updated_at, fused score (NULL for a neighbour), distance.
/// Entities are never rows (they are each hit's `connections`). The 1-hop
/// expansion is served by `idx_edges_source` / `idx_edges_target`.
///
/// A neighbour only fills slots the direct hits leave free (both lists are
/// capped at `:limit`, direct hits first). Since extracted facts link to
/// entities, not to each other, a fact's neighbours are mostly entities, and
/// those are excluded; the expansion matters for the working-memory graph
/// (turns and their subjects).
pub(super) fn graph_query_sql(legs: Legs) -> String {
    format!(
        "{},
            graph_context AS (
                SELECT node_id FROM fused
                UNION
                SELECT target_id AS node_id FROM edges
                WHERE source_id IN (SELECT node_id FROM fused)
                  AND (valid_until IS NULL OR :after IS NULL OR CAST(valid_until AS TEXT) >= :after)
                  AND (valid_from IS NULL OR :before IS NULL OR CAST(valid_from AS TEXT) <= :before)
                  AND ccl IN (SELECT value FROM json_each(:ccl))
                UNION
                SELECT source_id AS node_id FROM edges
                WHERE target_id IN (SELECT node_id FROM fused)
                  AND (valid_until IS NULL OR :after IS NULL OR CAST(valid_until AS TEXT) >= :after)
                  AND (valid_from IS NULL OR :before IS NULL OR CAST(valid_from AS TEXT) <= :before)
                  AND ccl IN (SELECT value FROM json_each(:ccl))
            )
            SELECT n.id, n.payload, n.ccl, n.updated_at, rm.fused_score,
                   CASE WHEN rm.node_id IS NULL THEN NULL ELSE {distance} END,
                   n.source_episode_id
            FROM nodes n
            JOIN graph_context gc ON n.id = gc.node_id
            LEFT JOIN fused rm ON rm.node_id = n.id
            WHERE n.tenant_id = :tenant AND n.status = 'active' AND {not_entity}
              AND (n.created_at >= :after OR :after IS NULL)
              AND (n.created_at <= :before OR :before IS NULL)
              AND n.ccl IN (SELECT value FROM json_each(:ccl))
            -- Rank by SEARCH quality, not decay score: direct hits first by
            -- fused score, then the 1-hop neighbours, relevance as a tiebreak
            -- (field-report round 2, ranking nit), id last for determinism.
            ORDER BY (rm.fused_score IS NULL), rm.fused_score DESC,
                     rm.vector_rank NULLS LAST, rm.keyword_rank NULLS LAST,
                     n.relevance_score DESC, n.id
            LIMIT :limit",
        fused_hits_sql(legs),
        distance = reported_distance(Target::Nodes, legs),
        not_entity = not_entity("n"),
    )
}

/// The graph leg's weight for one recall: off when the call says so, the
/// configured weight by default, and (the call asking for it while the
/// configuration has it off) the default weight.
fn graph_weight(ranking: &Ranking, opts: &RecallOptions) -> f64 {
    match opts.graph {
        Some(false) => 0.0,
        Some(true) if ranking.graph_weight <= 0.0 => crate::domain::tuning::DEFAULT_GRAPH_WEIGHT,
        _ => ranking.graph_weight,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn query_with_graph(
    conn: &Connection,
    ranking: &Ranking,
    query_text: &str,
    query_embedding: &[f32],
    tenant_id: &TenantId,
    time_filter: &TimeFilter,
    ccl_filter: &[String],
    limit: usize,
    opts: &RecallOptions,
) -> Result<Vec<MemoryResult>> {
    let ccl_json = serde_json::to_string(ccl_filter)?;
    // The keyword leg runs only when the query yields safe FTS terms (see
    // `fts_match_query`); otherwise vector recall carries the search alone.
    let mut p = FusedParams::new(
        ranking,
        query_text,
        query_embedding,
        tenant_id,
        Some(ccl_json.clone()),
        time_filter,
        limit,
        opts,
    );
    if !p.any_leg() {
        return Ok(Vec::new());
    }
    let w_graph = graph_weight(ranking, opts);
    if w_graph > 0.0 {
        let seed_hits = opts.graph_seed_hits.unwrap_or(ranking.graph_seed_hits);
        let hits = if seed_hits > 0 {
            let mut first = p.clone();
            first.limit = seed_hits as i64;
            let mut stmt = conn.prepare(&format!(
                "{} SELECT node_id FROM fused",
                fused_hits_sql(first.legs)
            ))?;
            stmt.query_map(first.bindings().as_slice(), |r| r.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let seeds = super::graph_leg::graph_seeds(conn, tenant_id, query_text, &hits)?;
        p.with_graph(&seeds, w_graph);
    }
    let w_cat = opts.category_weight.unwrap_or(ranking.category_weight);
    if let Some(probe) = &opts.category
        && w_cat > 0.0
    {
        let subjects = super::graph_leg::category_subjects(conn, tenant_id, query_text)?;
        p.with_category(&subjects, &probe.embedding, w_cat);
    }
    if ranking.title_weight > 0.0
        && let Some(fts) = p.fts.clone()
    {
        let hits = title_hits(conn, tenant_id, &ccl_json, &fts, query_text, p.leg_k)?;
        p.with_title(&hits, ranking.title_weight);
    }
    // Read a wider pool when selection is on (a turn cap), then pick
    // `limit` from it.
    let selection = opts.selection.unwrap_or(ranking.selection);
    p.limit = selection.pool(limit) as i64;
    let mut stmt = conn.prepare(&graph_query_sql(p.legs))?;

    let mut rows: Vec<Row> = stmt
        .query_map(p.bindings().as_slice(), |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, Option<f64>>(4)?,
                row.get::<_, Option<f64>>(5)?,
                row.get::<_, Option<i64>>(6)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if selection.is_active() {
        rows = select_rows(rows, limit, &selection);
    }
    rows.truncate(limit);

    // Collect node IDs for relevance boost
    let node_ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
    if !node_ids.is_empty() {
        boost_relevance(conn, &node_ids)?;
    }

    // Build token-optimized output with 1-hop connections
    let mut results = Vec::new();
    for (node_id, payload_json, ccl, updated_at, score, distance, _) in rows {
        let payload: serde_json::Value =
            serde_json::from_str(&payload_json).unwrap_or(serde_json::Value::Null);
        let mut result = MemoryResult::bare(
            payload_str(&payload, "fact").unwrap_or_default(),
            ccl,
            updated_at,
        );
        result.connections = connections(conn, node_id, &ccl_json)?;
        // Surface the archive reference so a hit can be traced/fetched.
        result.data_id = payload_str(&payload, "dataId");
        result.score = score.filter(|_| ranking.include_scores);
        result.distance = distance;
        results.push(result);
    }

    Ok(results)
}

/// Most keyword matches the title leg reads titles from.
const TITLE_CANDIDATES: i64 = 200;

/// The title leg of an STM recall (see [`crate::domain::title`]): of the
/// active document facts (those with a `dataId`) in `ccl_json`'s layers that
/// match the keyword query `fts` (best BM25 first, at most
/// [`TITLE_CANDIDATES`]), those whose first line carries the query's words,
/// best first, at most `leg_k`. A document fact's first line is its
/// summary's heading; dialogue facts have no `dataId`, so never take part.
fn title_hits(
    conn: &Connection,
    tenant_id: &TenantId,
    ccl_json: &str,
    fts: &str,
    query_text: &str,
    leg_k: i64,
) -> Result<Vec<i64>> {
    let mut stmt = conn.prepare(
        "SELECT n.id, f.fact
         FROM fts_nodes f CROSS JOIN nodes n ON n.id = f.rowid
         WHERE fts_nodes MATCH ?1
           AND n.tenant_id = ?2 AND n.status = 'active'
           AND CASE WHEN json_valid(n.payload)
                    THEN json_extract(n.payload, '$.dataId') END IS NOT NULL
           AND n.ccl IN (SELECT value FROM json_each(?3))
         ORDER BY f.rank, n.id
         LIMIT ?4",
    )?;
    let candidates: Vec<(i64, String)> = stmt
        .query_map(params![fts, tenant_id.0, ccl_json, TITLE_CANDIDATES], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?))
        })?
        .filter_map(|row| match row {
            Ok((id, Some(fact))) => {
                crate::domain::title::first_line(&fact).map(|t| Ok((id, t.to_string())))
            }
            Ok(_) => None,
            Err(e) => Some(Err(e)),
        })
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut hits = crate::domain::title::title_leg(&candidates, query_text);
    hits.truncate(leg_k.max(0) as usize);
    Ok(hits)
}

/// A recall row: id, payload, ccl, updated_at, fused score (NULL for a
/// graph neighbour), reported distance, source turn.
type Row = (
    i64,
    String,
    String,
    String,
    Option<f64>,
    Option<f64>,
    Option<i64>,
);

/// Pick `limit` of `rows` (best first) by `selection` (see
/// [`crate::domain::selection`]).
fn select_rows(
    rows: Vec<Row>,
    limit: usize,
    selection: &crate::domain::selection::Selection,
) -> Vec<Row> {
    let turns: Vec<Option<i64>> = rows.iter().map(|r| r.6).collect();
    let order = crate::domain::selection::select(&turns, limit, selection);
    let mut slots: Vec<Option<Row>> = rows.into_iter().map(Some).collect();
    order.into_iter().filter_map(|i| slots[i].take()).collect()
}

/// Dialogue turns (episodes) matching a query: the same fused vector +
/// keyword search as facts, over `fts_episodes` / `vec_episodes`, best
/// first, at most `limit`. Each hit is the turn's original text with
/// `source = "dialogue"` and the time it was said. Reading a turn changes
/// nothing (episodes don't decay).
#[allow(clippy::too_many_arguments)]
pub(super) fn search_episodes(
    conn: &Connection,
    ranking: &Ranking,
    query_text: &str,
    query_embedding: &[f32],
    tenant_id: &TenantId,
    time_filter: &TimeFilter,
    ccl_filter: &[String],
    limit: usize,
    opts: &RecallOptions,
) -> Result<Vec<MemoryResult>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let p = FusedParams::new(
        ranking,
        query_text,
        query_embedding,
        tenant_id,
        Some(serde_json::to_string(ccl_filter)?),
        time_filter,
        limit,
        opts,
    );
    if !p.any_leg() {
        return Ok(Vec::new());
    }
    let sql = format!(
        "{}
            SELECT e.raw_dialogue, e.ccl, e.created_at, e.occurred_at, rm.fused_score, {distance}
            FROM fused rm JOIN episodes e ON e.id = rm.node_id
            ORDER BY rm.fused_score DESC, rm.vector_rank NULLS LAST, rm.keyword_rank NULLS LAST, e.id",
        fused_hits_sql_for(Target::Episodes, p.legs),
        distance = reported_distance(Target::Episodes, p.legs),
    );
    let mut stmt = conn.prepare(&sql)?;
    let hits = stmt
        .query_map(p.bindings().as_slice(), |row| {
            let mut hit = MemoryResult::bare(row.get(0)?, row.get(1)?, row.get(2)?);
            hit.source = Some(SOURCE_DIALOGUE.to_string());
            hit.occurred_at = row.get(3)?;
            hit.score = row
                .get::<_, Option<f64>>(4)?
                .filter(|_| ranking.include_scores);
            hit.distance = row.get(5)?;
            Ok(hit)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(hits)
}

/// A node's 1-hop edges in both directions (`?1` node id, `?2` CCL layers as a
/// JSON array), each with the neighbour's payload. Served by
/// `idx_edges_source` / `idx_edges_target`.
pub(super) const CONNECTIONS_SQL: &str = "
    SELECT e.relation, e.ccl, CAST(e.valid_from AS TEXT), CAST(e.valid_until AS TEXT), n2.payload,
           e.label
    FROM edges e
    JOIN nodes n2 ON n2.id = e.target_id
    WHERE e.source_id = ?1
      AND e.ccl IN (SELECT value FROM json_each(?2))
    UNION ALL
    SELECT e.relation, e.ccl, CAST(e.valid_from AS TEXT), CAST(e.valid_until AS TEXT), n2.payload,
           e.label
    FROM edges e
    JOIN nodes n2 ON n2.id = e.source_id
    WHERE e.target_id = ?1
      AND e.ccl IN (SELECT value FROM json_each(?2))";

/// A node's 1-hop connections (both edge directions) within the CCL layers in
/// `ccl_json`, each naming the neighbour by its fact text.
fn connections(conn: &Connection, node_id: i64, ccl_json: &str) -> Result<Vec<MemoryConnection>> {
    let mut edge_stmt = conn.prepare(CONNECTIONS_SQL)?;

    let connections = edge_stmt
        .query_map(params![node_id, ccl_json], |row| {
            let entity_payload: String = row.get(4)?;
            let ep: serde_json::Value =
                serde_json::from_str(&entity_payload).unwrap_or(serde_json::Value::Null);
            Ok(MemoryConnection {
                relation: row.get(0)?,
                label: row.get(5)?,
                entity: payload_str(&ep, "fact").unwrap_or_default(),
                ccl: row.get(1)?,
                valid_from: row.get(2)?,
                valid_until: row.get(3)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(connections)
}

pub(super) fn find_similar_nodes(
    conn: &Connection,
    embedding: &[f32],
    tenant_id: &TenantId,
    threshold: f64,
    limit: usize,
) -> Result<Vec<(MemoryNode, f64)>> {
    let query = format!(
        "
            SELECT {NODE_COLUMNS}, v.distance
            FROM vec_nodes v
            JOIN nodes n ON n.id = v.node_id
            WHERE v.embedding MATCH ?1 AND k = ?2
              AND n.tenant_id = ?3 AND n.status = 'active'
              AND v.distance <= ?4
            ORDER BY v.distance ASC
            LIMIT ?5;
        "
    );

    let mut stmt = conn.prepare(&query)?;
    let hits = stmt
        .query_map(
            params![
                as_blob(embedding),
                knn_k(limit),
                tenant_id.0,
                threshold,
                limit as i64
            ],
            |row| Ok((row_to_node(row)?, row.get::<_, f64>(10)?)),
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::ranking::rrf_fuse;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::schema::init_schema;

    /// The SQL fusion and the shared `rrf_fuse` must not drift: over the same
    /// leg rankings (read back from the query's own leg CTEs) they give the
    /// same candidates, order and scores, for several settings.
    #[test]
    fn sql_fusion_matches_rrf_fuse() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let facts = [
            ("alpha zebra", [1.0, 0.0, 0.0, 0.0]),
            ("beta", [0.9, 0.3, 0.0, 0.0]),
            ("gamma zebra zebra", [0.7, 0.7, 0.0, 0.0]),
            ("delta zebra zebra zebra", [0.0, 0.0, 0.0, 1.0]),
            ("epsilon", [0.5, 0.5, 0.5, 0.5]),
            ("zeta zebra", [0.2, 0.9, 0.1, 0.0]),
        ];
        for (fact, emb) in facts {
            super::super::graph::store_node(
                &conn,
                &MemoryNode {
                    id: None,
                    tenant_id: TenantId("A".into()),
                    source_episode_id: None,
                    payload: serde_json::json!({ "fact": fact }),
                    status: "active".into(),
                    ccl: "reality".into(),
                    is_explicit: true,
                    support_count: 1,
                    relevance_score: 1.0,
                    context_key: None,
                },
                &emb,
            )
            .unwrap();
        }
        let ids = |sql: &str, p: &FusedParams| -> Vec<i64> {
            let mut stmt = conn.prepare(sql).unwrap();
            stmt.query_map(p.bindings().as_slice(), |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        let settings = [
            Ranking::default(),
            Ranking {
                rrf_k: 0.0,
                ..Ranking::default()
            },
            Ranking {
                vector_weight: 2.0,
                keyword_weight: 0.5,
                leg_k_factor: 1,
                ..Ranking::default()
            },
            Ranking {
                keyword_weight: 0.0,
                ..Ranking::default()
            },
        ];
        for ranking in settings {
            let p = FusedParams::new(
                &ranking,
                "zebra",
                &[1.0, 0.0, 0.0, 0.0],
                &TenantId("A".into()),
                None,
                &TimeFilter::default(),
                4,
                &RecallOptions::default(),
            );
            let ctes = fused_hits_sql(p.legs);
            let vector = ids(
                &format!("{ctes} SELECT node_id FROM vector_leg ORDER BY leg_rank"),
                &p,
            );
            let keyword = ids(
                &format!("{ctes} SELECT node_id FROM keyword_leg ORDER BY leg_rank"),
                &p,
            );
            assert!(!vector.is_empty(), "{ranking:?}");
            // A zero-weight keyword leg isn't run (W3R-4).
            assert_eq!(keyword.is_empty(), !p.legs.keyword, "{ranking:?}");

            let mut stmt = conn
                .prepare(&format!("{ctes} SELECT node_id, fused_score FROM fused"))
                .unwrap();
            let sql: Vec<(i64, f64)> = stmt
                .query_map(p.bindings().as_slice(), |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();

            let mut expected = rrf_fuse(&vector, &keyword, &ranking);
            expected.truncate(4);
            let order = |v: &[(i64, f64)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
            assert_eq!(order(&sql), order(&expected), "{ranking:?}");
            for ((_, a), (_, b)) in sql.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-12, "{ranking:?}: {a} vs {b}");
            }
        }
    }
}
