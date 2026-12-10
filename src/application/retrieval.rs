use crate::domain::category::category_word;
use crate::domain::models::{CategoryProbe, MemoryResult, RecallOptions, TenantId, TimeFilter};
use crate::domain::ports::{Embedder, MemoryRepository};
use anyhow::Result;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Category-word embeddings kept in memory, at most this many (the cache is
/// cleared when full; the words of real questions are few).
const CATEGORY_CACHE: usize = 512;

pub struct RetrievalService {
    embedder: Arc<dyn Embedder>,
    memory_repo: Arc<dyn MemoryRepository>,
    /// Embeddings of category words already seen (see [`Self::category`]).
    categories: Mutex<HashMap<String, Vec<f32>>>,
}

impl RetrievalService {
    pub fn new(embedder: Arc<dyn Embedder>, memory_repo: Arc<dyn MemoryRepository>) -> Self {
        Self {
            embedder,
            memory_repo,
            categories: Mutex::new(HashMap::new()),
        }
    }

    /// The category word of `query` with its embedding (see
    /// `domain::category`), or `None` when the query names no category. The
    /// word is embedded once per process; a failed embedding gives `None`
    /// (the search runs without the category leg).
    pub async fn category(&self, query: &str) -> Option<CategoryProbe> {
        let word = category_word(query)?;
        let cached = self
            .categories
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&word)
            .cloned();
        let embedding = match cached {
            Some(e) => e,
            None => match self.embedder.embed_text(&word).await {
                Ok(e) => {
                    let mut cache = self.categories.lock().unwrap_or_else(|e| e.into_inner());
                    if cache.len() >= CATEGORY_CACHE {
                        cache.clear();
                    }
                    cache.insert(word.clone(), e.clone());
                    e
                }
                Err(e) => {
                    tracing::warn!(error = %e, "category word not embedded; searching without it");
                    return None;
                }
            },
        };
        Some(CategoryProbe { word, embedding })
    }

    /// Retrieve up to `limit` relevant facts, with graph traversal and
    /// temporal filtering. Returns token-optimized MemoryResult (no internal
    /// IDs; a fused score only when `[retrieval] include_scores` is on).
    pub async fn query(
        &self,
        tenant_id: &TenantId,
        raw_query: &str,
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
    ) -> Result<Vec<MemoryResult>> {
        // 1. Generate embedding for the raw query string
        let embedding = self.embedder.embed_text(raw_query).await?;

        // 2. Perform hybrid search with graph traversal + temporal filtering
        let results = self.memory_repo.query_with_graph(
            raw_query,
            &embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
        )?;

        Ok(results)
    }

    /// Embed a query once, to reuse across [`Self::facts`] and
    /// [`Self::dialogue`].
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.embedder.embed_text(text).await
    }

    /// [`Self::query`] for an already-embedded query, with recall options
    /// (relevance cutoff, distances).
    #[allow(clippy::too_many_arguments)]
    pub fn facts(
        &self,
        tenant_id: &TenantId,
        raw_query: &str,
        embedding: &[f32],
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>> {
        self.memory_repo.query_facts(
            raw_query,
            embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
            opts,
        )
    }

    /// The `limit` original dialogue turns that best match the query
    /// (`source = "dialogue"`).
    #[allow(clippy::too_many_arguments)]
    pub fn dialogue(
        &self,
        tenant_id: &TenantId,
        raw_query: &str,
        embedding: &[f32],
        time_filter: &TimeFilter,
        ccl_filter: &[String],
        limit: usize,
        opts: &RecallOptions,
    ) -> Result<Vec<MemoryResult>> {
        self.memory_repo.search_episodes(
            raw_query,
            embedding,
            tenant_id,
            time_filter,
            ccl_filter,
            limit,
            opts,
        )
    }

    /// Recency backbone for the working-memory map (STM-WORKING-MEMORY slice 3):
    /// the most-recent situational notes in one context, newest first. Passive —
    /// no embedding, no boost.
    pub fn recent_in_context(
        &self,
        tenant_id: &TenantId,
        ccl_filter: &[String],
        context_key: &str,
        limit: usize,
    ) -> Result<Vec<MemoryResult>> {
        self.memory_repo
            .recent_in_context(tenant_id, ccl_filter, context_key, limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct Counting {
        calls: AtomicUsize,
        texts: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl Embedder for Counting {
        async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.texts.lock().unwrap().push(text.to_string());
            Ok(vec![0.0, 0.0, 1.0, 0.0])
        }
    }

    fn service(embedder: Arc<Counting>) -> RetrievalService {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        RetrievalService::new(embedder, Arc::new(SqliteMemoryRepository::new(conn)))
    }

    #[tokio::test]
    async fn a_category_word_is_embedded_once() {
        let embedder = Arc::new(Counting::default());
        let s = service(embedder.clone());
        let a = s.category("What hobbies does Ana have?").await.unwrap();
        assert_eq!(a.word, "hobbies");
        assert_eq!(a.embedding, vec![0.0, 0.0, 1.0, 0.0]);
        let b = s.category("Which hobbies has Ben tried?").await.unwrap();
        assert_eq!(b, a);
        assert_eq!(embedder.calls.load(Ordering::Relaxed), 1);
        assert_eq!(*embedder.texts.lock().unwrap(), vec!["hobbies".to_string()]);
    }

    #[tokio::test]
    async fn a_query_without_a_category_costs_nothing() {
        let embedder = Arc::new(Counting::default());
        let s = service(embedder.clone());
        assert!(s.category("Where does Dana live now?").await.is_none());
        assert_eq!(embedder.calls.load(Ordering::Relaxed), 0);
    }
}
