//! SQLite implementation of the STM [`MemoryRepository`].
//!
//! One `rusqlite::Connection` per store. The trait impl below is a dispatch
//! table; the SQL lives in one submodule per responsibility:
//!
//! - [`graph`]: writes to the memory graph (episodes, nodes, edges, support,
//!   content, read reinforcement).
//! - [`graph_leg`]: links from facts to entities and periods, and the seeds
//!   of the graph leg of search.
//! - [`search`]: hybrid vector + keyword recall, graph expansion, dedup lookup.
//! - [`working`]: the per-context working-memory view (recent turns and their
//!   `about` subjects).
//! - [`lifecycle`]: decay sweep, deletion, export and reset.
//! - [`inspect`]: read-only statistics and listings.
//! - [`registry`]: the CCL layer registry.
//! - [`commands`]: the processed-command ledger (idempotent bus commands).
//! - [`enrich`]: the facts still without questions, for `neurolithe enrich`.
//! - [`vector_index`]: the `vec_nodes` KNN index rules shared by the above.

mod commands;
mod enrich;
mod graph;
pub(crate) mod graph_leg;
mod inspect;
mod lifecycle;
mod registry;
mod search;
mod subjects;
mod vector_index;
mod working;

#[cfg(test)]
mod category_tests;
#[cfg(test)]
mod graph_tests;
#[cfg(test)]
mod index_tests;
#[cfg(test)]
mod ranking_tests;
#[cfg(test)]
mod recall_tests;
#[cfg(test)]
mod regression_tests;
#[cfg(test)]
mod subjects_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod title_tests;

use crate::domain::decay::DecayEngine;
use crate::domain::models::{
    CclDefinition, Edge, Episode, MemoryNode, MemoryResult, RecallOptions, SessionId, TenantId,
    TimeFilter,
};
use crate::domain::ports::{EntityLink, MemoryRepository, StmNodeSummary, StmStats};
use crate::domain::tuning::Ranking;
use anyhow::Result;
use rusqlite::Connection;

pub struct SqliteMemoryRepository {
    conn: Connection,
    /// Keeps the workspace marked "open" (its shared advisory lock) for
    /// exactly as long as this connection lives — i.e. as long as anything
    /// still holds the repository.
    _lease: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// How search fuses its vector and keyword legs (`[retrieval]`).
    ranking: Ranking,
}

impl SqliteMemoryRepository {
    pub fn new(conn: Connection) -> Self {
        Self {
            conn,
            _lease: None,
            ranking: Ranking::default(),
        }
    }

    /// Use `ranking` for search instead of the defaults.
    pub fn with_ranking(mut self, ranking: Ranking) -> Self {
        self.ranking = ranking;
        self
    }

    /// Tie a workspace lease to this repository's connection lifetime.
    pub fn with_lease(mut self, lease: std::sync::Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self._lease = Some(lease);
        self
    }
}

impl MemoryRepository for SqliteMemoryRepository {
    fn store_ccl_definition(&self, definition: &CclDefinition) -> Result<()> {
        registry::store_ccl_definition(&self.conn, definition)
    }

    fn get_ccl_definitions(&self, tenant_id: &TenantId) -> Result<Vec<CclDefinition>> {
        registry::get_ccl_definitions(&self.conn, tenant_id)
    }

    fn store_episode(&self, episode: &Episode) -> Result<i64> {
        graph::store_episode(&self.conn, episode)
    }

    fn store_node(&self, node: &MemoryNode, embedding: &[f32]) -> Result<i64> {
        graph::store_node(&self.conn, node, embedding)
    }

    fn fact_sources(&self, tenant_id: &TenantId) -> Result<Vec<(String, Option<i64>)>> {
        inspect::fact_sources(&self.conn, tenant_id)
    }

    fn graph_stats(&self, tenant_id: &TenantId) -> Result<(usize, usize)> {
        inspect::graph_stats(&self.conn, tenant_id)
    }

    fn link_entity(&self, tenant_id: &TenantId, fact_id: i64, link: &EntityLink) -> Result<()> {
        graph_leg::link_entity(&self.conn, tenant_id, fact_id, link)
    }

    fn known_entities(
        &self,
        tenant_id: &TenantId,
        text: &str,
        limit: usize,
    ) -> Result<Vec<crate::domain::ports::KnownEntity>> {
        graph_leg::known_entities(&self.conn, tenant_id, text, limit)
    }

    fn entities_named_in(
        &self,
        tenant_id: &TenantId,
        text: &str,
    ) -> Result<Vec<crate::domain::ports::KnownEntity>> {
        graph_leg::entities_named_in(&self.conn, tenant_id, text)
    }

    fn graph_shape(&self, tenant_id: &TenantId) -> Result<crate::domain::ports::GraphShape> {
        graph_leg::graph_shape(&self.conn, tenant_id)
    }

    fn link_period(
        &self,
        tenant_id: &TenantId,
        fact_id: i64,
        from: &str,
        to: &str,
        ccl: &str,
    ) -> Result<()> {
        graph_leg::link_period(&self.conn, tenant_id, fact_id, from, to, ccl)
    }

    fn store_edge(&self, edge: &Edge) -> Result<()> {
        graph::store_edge(&self.conn, edge)
    }

    fn hybrid_search(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        search::hybrid_search(
            &self.conn,
            &self.ranking,
            query_text,
            query_embedding,
            tenant_id,
            limit,
        )
    }

    fn query_facts(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>> {
        search::query_with_graph(
            &self.conn,
            &self.ranking,
            query_text,
            query_embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
            opts,
        )
    }

    fn search_episodes(
        &self,
        query_text: &str,
        query_embedding: &[f32],
        tenant_id: &TenantId,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>> {
        search::search_episodes(
            &self.conn,
            &self.ranking,
            query_text,
            query_embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
            opts,
        )
    }

    fn index_episode(&self, episode_id: i64, embedding: &[f32]) -> Result<()> {
        graph::index_episode(&self.conn, episode_id, embedding)
    }

    fn get_episode(&self, episode_id: i64) -> Result<Option<Episode>> {
        enrich::get_episode(&self.conn, episode_id)
    }

    fn facts_without_questions(&self, tenant_id: &TenantId) -> Result<Vec<MemoryNode>> {
        enrich::facts_without_questions(&self.conn, tenant_id)
    }

    fn documents_without_subjects(&self, tenant_id: &TenantId) -> Result<Vec<MemoryNode>> {
        subjects::documents_without_subjects(&self.conn, tenant_id)
    }

    fn set_document_subjects(
        &self,
        tenant_id: &TenantId,
        fact_id: i64,
        subjects: &[crate::domain::subjects::Subject],
    ) -> Result<()> {
        subjects::set_document_subjects(&self.conn, tenant_id, fact_id, subjects)
    }

    fn set_search_key(
        &self,
        node_id: i64,
        payload: &serde_json::Value,
        embedding: &[f32],
    ) -> Result<()> {
        enrich::set_search_key(&self.conn, node_id, payload, embedding)
    }

    fn recent_episodes(
        &self,
        tenant_id: &TenantId,
        session_id: &SessionId,
        before_id: i64,
        limit: usize,
    ) -> Result<Vec<Episode>> {
        graph::recent_episodes(&self.conn, tenant_id, session_id, before_id, limit)
    }

    fn recent_in_context(
        &self,
        tenant_id: &TenantId,
        ccl_filter: &[String],
        context_key: &str,
        limit: usize,
    ) -> Result<Vec<MemoryResult>> {
        working::recent_in_context(&self.conn, tenant_id, ccl_filter, context_key, limit)
    }

    fn boost_relevance(&self, node_ids: &[i64]) -> Result<()> {
        graph::boost_relevance(&self.conn, node_ids)
    }

    fn find_similar_nodes(
        &self,
        embedding: &[f32],
        tenant_id: &TenantId,
        threshold: f64,
        limit: usize,
    ) -> Result<Vec<(MemoryNode, f64)>> {
        search::find_similar_nodes(&self.conn, embedding, tenant_id, threshold, limit)
    }

    fn update_node_support(
        &self,
        node_id: i64,
        new_payload: Option<&serde_json::Value>,
    ) -> Result<()> {
        graph::update_node_support(&self.conn, node_id, new_payload)
    }

    fn update_node_content(
        &self,
        node_id: i64,
        payload: &serde_json::Value,
        embedding: &[f32],
    ) -> Result<()> {
        graph::update_node_content(&self.conn, node_id, payload, embedding)
    }

    fn delete_tenant(&self, tenant_id: &TenantId) -> Result<()> {
        lifecycle::delete_tenant(&self.conn, tenant_id)
    }

    fn export_tenant(&self, tenant_id: &TenantId) -> Result<String> {
        lifecycle::export_tenant(&self.conn, tenant_id)
    }

    fn sweep_decay(&self, engine: &DecayEngine) -> Result<()> {
        lifecycle::sweep_decay(&self.conn, engine)
    }

    fn find_document_nodes(&self, data_id: &str) -> Result<Vec<MemoryNode>> {
        search::find_document_nodes(&self.conn, data_id)
    }

    fn replace_document_node(
        &self,
        data_id: &str,
        node: &MemoryNode,
        embedding: &[f32],
    ) -> Result<i64> {
        graph::replace_document_node(&self.conn, data_id, node, embedding)
    }

    fn hydrate_document(
        &self,
        data_id: &str,
        fallback: &MemoryNode,
        embedding: &[f32],
    ) -> Result<crate::domain::ports::Hydrated> {
        graph::hydrate_document(&self.conn, data_id, fallback, embedding)
    }

    fn stm_stats(&self) -> Result<StmStats> {
        inspect::stm_stats(&self.conn)
    }

    fn find_working_subject(
        &self,
        tenant_id: &TenantId,
        context_key: &str,
        data_id: &str,
    ) -> Result<Option<i64>> {
        working::find_working_subject(&self.conn, tenant_id, context_key, data_id)
    }

    fn list_node_summaries(
        &self,
        limit: usize,
        offset: usize,
        status: Option<&str>,
        contains: Option<&str>,
    ) -> Result<Vec<StmNodeSummary>> {
        inspect::list_node_summaries(&self.conn, limit, offset, status, contains)
    }

    fn count_by_data_id(&self, data_id: &str) -> Result<i64> {
        inspect::count_by_data_id(&self.conn, data_id)
    }

    fn is_command_processed(&self, command_id: &str) -> Result<bool> {
        commands::is_command_processed(&self.conn, command_id)
    }

    fn mark_command_processed(&self, command_id: &str) -> Result<()> {
        commands::mark_command_processed(&self.conn, command_id)
    }

    fn sweep_processed_commands(&self, older_than_days: i64) -> Result<usize> {
        commands::sweep_processed_commands(&self.conn, older_than_days)
    }

    fn delete_nodes_by_data_id(&self, data_id: &str) -> Result<()> {
        lifecycle::delete_nodes_by_data_id(&self.conn, data_id)
    }

    fn reset_store(&self) -> Result<()> {
        lifecycle::reset_store(&self.conn)
    }
}
