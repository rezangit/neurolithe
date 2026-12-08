use crate::domain::models::{Episode, MemoryResult, SessionId, TenantId, TimeFilter};
use crate::domain::ports::{ChatModel, Embedder, MemoryRepository};
use crate::domain::tuning::{CHARS_PER_TOKEN, SESSION_CONTEXT_K};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The optimized context window returned by push_dialogue
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextWindow {
    /// Dense summary of older messages that were compressed
    pub summary: Option<String>,
    /// The most recent raw messages still in the buffer
    pub recent_messages: Vec<String>,
    /// Relevant facts from the knowledge graph
    pub relevant_facts: Vec<MemoryResult>,
    /// Set when the message was archived but learning from it (fact
    /// extraction) failed. The dialogue itself is safely stored, so the call
    /// still succeeds — retrying would archive the message twice (REV-1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_error: Option<String>,
    /// Non-fatal problems while building the window after the message was
    /// archived (e.g. compression or fact recall unavailable because no LLM /
    /// embedder is configured). The window is returned regardless.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// At most this many session buffers are kept in memory; beyond it the least
/// recently used session is evicted (REV-2 / SEC-12). The raw dialogue is always
/// archived as episodes, so eviction only drops the in-memory rolling window.
pub const MAX_SESSIONS: usize = 256;

/// A session untouched for this long is evicted on the next push (REV-2).
pub const SESSION_IDLE_TTL: Duration = Duration::from_secs(6 * 60 * 60);

/// Per-session buffer entry
#[derive(Debug, Clone)]
struct SessionBuffer {
    messages: Vec<String>,
    summary: Option<String>,
    token_count: usize,
    last_used: Instant,
}

impl SessionBuffer {
    fn new(now: Instant) -> Self {
        Self {
            messages: Vec::new(),
            summary: None,
            token_count: 0,
            last_used: now,
        }
    }
}

/// Buffers are keyed by tenant **and** session, so two tenants using the same
/// session id (e.g. the default one) never share a rolling window.
fn session_key(tenant_id: &TenantId, session_id: &SessionId) -> String {
    format!("{}\u{1f}{}", tenant_id.0, session_id.0)
}

/// Drop sessions idle for longer than `ttl`, then the least recently used ones
/// until at most `max` remain. `keep` (the session being pushed to) is never
/// evicted. Returns how many sessions were dropped.
fn evict_sessions(
    sessions: &mut HashMap<String, SessionBuffer>,
    now: Instant,
    ttl: Duration,
    max: usize,
    keep: &str,
) -> usize {
    let before = sessions.len();
    sessions.retain(|k, b| k == keep || now.saturating_duration_since(b.last_used) <= ttl);
    while sessions.len() > max {
        let Some(oldest) = sessions
            .iter()
            .filter(|(k, _)| k.as_str() != keep)
            .min_by_key(|(_, b)| b.last_used)
            .map(|(k, _)| k.clone())
        else {
            break;
        };
        sessions.remove(&oldest);
    }
    before - sessions.len()
}

/// Manages per-session message buffers with token counting and context compression.
/// Implements blueprint section 2.2 (Short-Term Memory / Context Compressor).
pub struct SessionManager {
    memory_repo: Arc<dyn MemoryRepository>,
    embedder: Arc<dyn Embedder>,
    /// Compresses old messages; `None` = no chat model (rolling window).
    chat: Option<Arc<dyn ChatModel>>,
    /// Per-session buffers, keyed by [`session_key`], bounded by
    /// [`MAX_SESSIONS`] and [`SESSION_IDLE_TTL`].
    sessions: Mutex<HashMap<String, SessionBuffer>>,
    /// Max token count before triggering compression
    token_threshold: usize,
    /// Number of recent messages to keep raw after compression
    keep_recent: usize,
}

impl SessionManager {
    pub fn new(
        memory_repo: Arc<dyn MemoryRepository>,
        embedder: Arc<dyn Embedder>,
        chat: Option<Arc<dyn ChatModel>>,
        token_threshold: usize,
        keep_recent: usize,
    ) -> Self {
        Self {
            memory_repo,
            embedder,
            chat,
            sessions: Mutex::new(HashMap::new()),
            token_threshold,
            keep_recent,
        }
    }

    /// Rough token estimation: [`CHARS_PER_TOKEN`] characters per token.
    fn estimate_tokens(text: &str) -> usize {
        text.len() / CHARS_PER_TOKEN
    }

    /// Number of session buffers currently held in memory.
    pub fn session_count(&self) -> usize {
        self.lock_sessions().len()
    }

    fn lock_sessions(&self) -> std::sync::MutexGuard<'_, HashMap<String, SessionBuffer>> {
        // A poisoned lock only means another push panicked mid-update; the map
        // itself is still structurally valid, so keep serving.
        self.sessions.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Push a new message to the session buffer.
    ///
    /// Returns the optimized context window
    /// ([Dense Summary] + [Most Recent Raw Messages] + [Relevant Graph Facts])
    /// together with the id of the episode the raw message was archived as, so
    /// the caller can attribute extracted facts to it.
    ///
    /// Only a failure to **archive** the message is an error. Once it is
    /// stored, compression or recall problems (e.g. no LLM configured) degrade
    /// the window and are reported in [`ContextWindow::warnings`] instead —
    /// failing the call would invite a retry that archives the message twice.
    ///
    /// `occurred_at` is when the turn was said (`None` = now). The archived
    /// turn is also embedded and indexed (best-effort), so recall can return
    /// the original wording.
    pub async fn push_dialogue(
        &self,
        tenant_id: &TenantId,
        session_id: &SessionId,
        new_message: &str,
        ccl: &str,
        occurred_at: Option<&str>,
    ) -> Result<(ContextWindow, i64)> {
        let message_tokens = Self::estimate_tokens(new_message);
        let key = session_key(tenant_id, session_id);
        let mut warnings = Vec::new();

        // 1. Archive the raw dialogue as an episode (Ground-Truth Preservation)
        let episode = Episode {
            id: None,
            tenant_id: tenant_id.clone(),
            session_id: session_id.clone(),
            raw_dialogue: new_message.to_string(),
            ccl: ccl.to_string(),
            created_at: None,
            occurred_at: occurred_at.map(str::to_string),
        };
        let episode_id = self.memory_repo.store_episode(&episode)?;

        // 1b. Embed the turn once: it indexes the episode for dialogue recall
        // and is the query for the relevant facts below.
        let embedding = match self.embedder.embed_text(new_message).await {
            Ok(v) => {
                if let Err(e) = self.memory_repo.index_episode(episode_id, &v) {
                    tracing::warn!("could not index episode {episode_id}: {e:#}");
                    warnings.push(format!("dialogue indexing failed: {e:#}"));
                }
                Some(v)
            }
            Err(e) => {
                tracing::warn!("embedding failed (episode {episode_id}): {e:#}");
                warnings.push(format!("fact recall failed: {e:#}"));
                None
            }
        };

        // 2. Add to session buffer (evicting idle / least-recently-used sessions)
        let needs_compression = {
            let now = Instant::now();
            let mut sessions = self.lock_sessions();
            evict_sessions(&mut sessions, now, SESSION_IDLE_TTL, MAX_SESSIONS, &key);
            let buffer = sessions
                .entry(key.clone())
                .or_insert_with(|| SessionBuffer::new(now));
            buffer.last_used = now;
            buffer.messages.push(new_message.to_string());
            buffer.token_count += message_tokens;
            buffer.token_count > self.token_threshold
        };

        // 3. Over the threshold: summarize the oldest messages with the chat
        // LLM. Without one (or if it fails) the buffer becomes a plain rolling
        // window of the most recent messages — older ones stay archived as
        // episodes, so nothing is lost, and memory stays bounded. Not
        // configuring a chat LLM is a normal mode, so it is not a warning.
        if needs_compression {
            match &self.chat {
                None => self.trim_to_recent(&key),
                Some(chat) => {
                    if let Err(e) = self.compress_buffer(&key, chat.as_ref()).await {
                        tracing::warn!("context compression failed (episode {episode_id}): {e:#}");
                        warnings.push(format!("context compression failed: {e:#}"));
                        self.trim_to_recent(&key);
                    }
                }
            }
        }

        // 4. Get the current optimized state
        let (summary, recent_messages) = {
            let sessions = self.lock_sessions();
            match sessions.get(&key) {
                Some(buffer) => (buffer.summary.clone(), buffer.messages.clone()),
                None => (None, vec![new_message.to_string()]),
            }
        };

        // 5. Retrieve relevant graph facts for the latest message (best-effort).
        let relevant_facts = match embedding {
            None => Vec::new(),
            Some(embedding) => match self.relevant_facts(tenant_id, new_message, &embedding, ccl) {
                Ok(facts) => facts,
                Err(e) => {
                    tracing::warn!("fact recall failed (episode {episode_id}): {e:#}");
                    warnings.push(format!("fact recall failed: {e:#}"));
                    Vec::new()
                }
            },
        };

        Ok((
            ContextWindow {
                summary,
                recent_messages,
                relevant_facts,
                learning_error: None,
                warnings,
            },
            episode_id,
        ))
    }

    fn relevant_facts(
        &self,
        tenant_id: &TenantId,
        message: &str,
        embedding: &[f32],
        ccl: &str,
    ) -> Result<Vec<MemoryResult>> {
        self.memory_repo.query_with_graph(
            message,
            embedding,
            tenant_id,
            &TimeFilter::default(),
            &[ccl.to_string()],
            SESSION_CONTEXT_K,
        )
    }

    /// Drop all but the `keep_recent` newest messages (no summary is made; an
    /// existing summary is kept). The dropped messages remain archived as
    /// episodes.
    fn trim_to_recent(&self, key: &str) {
        let mut sessions = self.lock_sessions();
        let Some(buffer) = sessions.get_mut(key) else {
            return;
        };
        let excess = buffer.messages.len().saturating_sub(self.keep_recent);
        buffer.messages.drain(0..excess);
        buffer.token_count = buffer
            .messages
            .iter()
            .map(|m| Self::estimate_tokens(m))
            .sum::<usize>()
            + buffer
                .summary
                .as_deref()
                .map(Self::estimate_tokens)
                .unwrap_or(0);
    }

    /// Compress the oldest messages in a session buffer into a dense summary.
    /// A no-op if the session was evicted meanwhile.
    async fn compress_buffer(&self, key: &str, chat: &dyn ChatModel) -> Result<()> {
        let (messages_to_compress, existing_summary) = {
            let sessions = self.lock_sessions();
            let Some(buffer) = sessions.get(key) else {
                return Ok(());
            };
            if buffer.messages.len() <= self.keep_recent {
                return Ok(());
            }
            let compress_count = buffer.messages.len() - self.keep_recent;
            (
                buffer.messages[..compress_count].to_vec(),
                buffer.summary.clone(),
            )
        };

        let text_to_compress = match existing_summary {
            Some(existing) => format!(
                "Previous summary: {}\n\nNew messages:\n{}",
                existing,
                messages_to_compress.join("\n")
            ),
            None => messages_to_compress.join("\n"),
        };

        // Call LLM to compress
        let new_summary = chat.compress_context(&text_to_compress).await?;

        // Update the buffer: remove exactly the compressed messages, update summary
        let mut sessions = self.lock_sessions();
        let Some(buffer) = sessions.get_mut(key) else {
            return Ok(());
        };
        let drained = messages_to_compress.len().min(buffer.messages.len());
        buffer.messages.drain(0..drained);
        buffer.summary = Some(new_summary);
        buffer.token_count = buffer
            .messages
            .iter()
            .map(|m| Self::estimate_tokens(m))
            .sum::<usize>()
            + buffer
                .summary
                .as_deref()
                .map(Self::estimate_tokens)
                .unwrap_or(0);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_estimation() {
        assert_eq!(SessionManager::estimate_tokens("hello world"), 2); // 11 chars / 4 ≈ 2
        assert_eq!(SessionManager::estimate_tokens(""), 0);
    }

    #[test]
    fn test_context_window_serialization() {
        let ctx = ContextWindow {
            summary: Some("User discussed Rust programming.".into()),
            recent_messages: vec!["What about borrowing?".into()],
            relevant_facts: vec![],
            learning_error: None,
            warnings: vec![],
        };
        let json = serde_json::to_string(&ctx).unwrap();
        assert!(json.contains("borrowing"));
        // The optional diagnostics are omitted when empty.
        assert!(!json.contains("learning_error"));
        assert!(!json.contains("warnings"));
    }

    fn buf(now: Instant, age_secs: u64) -> SessionBuffer {
        SessionBuffer::new(now - Duration::from_secs(age_secs))
    }

    /// REV-2: sessions idle past the TTL are evicted; the one being pushed to
    /// is always kept.
    #[test]
    fn evict_drops_idle_sessions() {
        let now = Instant::now() + Duration::from_secs(10_000);
        let ttl = Duration::from_secs(100);
        let mut m = HashMap::new();
        m.insert("fresh".to_string(), buf(now, 10));
        m.insert("stale".to_string(), buf(now, 500));
        m.insert("keep".to_string(), buf(now, 500));

        let dropped = evict_sessions(&mut m, now, ttl, 10, "keep");

        assert_eq!(dropped, 1);
        assert!(m.contains_key("fresh"));
        assert!(
            m.contains_key("keep"),
            "the active session is never evicted"
        );
        assert!(!m.contains_key("stale"));
    }

    /// REV-2: beyond the cap, the least recently used sessions go first.
    #[test]
    fn evict_enforces_cap_in_lru_order() {
        let now = Instant::now() + Duration::from_secs(10_000);
        let mut m = HashMap::new();
        for (k, age) in [("a", 50), ("b", 40), ("c", 30), ("d", 20), ("new", 0)] {
            m.insert(k.to_string(), buf(now, age));
        }

        evict_sessions(&mut m, now, Duration::from_secs(3600), 3, "new");

        let mut left: Vec<_> = m.keys().cloned().collect();
        left.sort();
        assert_eq!(left, vec!["c", "d", "new"]);
    }

    use crate::domain::models::CclDefinition;
    use crate::domain::ports::ExtractedFact;
    use crate::infrastructure::database::init_db;
    use crate::infrastructure::repository::SqliteMemoryRepository;
    use crate::infrastructure::schema::init_schema;

    /// Embeds fine, but compression is unavailable.
    struct NoCompress;
    #[async_trait::async_trait]
    impl ChatModel for NoCompress {
        async fn extract_facts(
            &self,
            _d: &str,
            _c: &[CclDefinition],
        ) -> Result<Vec<ExtractedFact>> {
            Ok(vec![])
        }
        async fn generate_ccl_description(&self, _n: &str, _c: &str) -> Result<String> {
            Ok(String::new())
        }
        async fn compress_context(&self, _m: &str) -> Result<String> {
            anyhow::bail!("compressor down")
        }
    }

    #[async_trait::async_trait]
    impl Embedder for NoCompress {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            Ok(vec![0.5, 0.1, 0.0, 0.0])
        }
    }

    fn manager(token_threshold: usize, keep_recent: usize) -> SessionManager {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        SessionManager::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            Arc::new(NoCompress),
            Some(Arc::new(NoCompress)),
            token_threshold,
            keep_recent,
        )
    }

    /// REV-1: a compression failure after archiving degrades to an
    /// uncompressed window with a warning — it does not fail the push.
    #[tokio::test]
    async fn compression_failure_is_a_warning_not_an_error() {
        let sm = manager(0, 1);
        let (t, s) = (TenantId("t".into()), SessionId("s".into()));
        sm.push_dialogue(&t, &s, "first message", "reality", None)
            .await
            .unwrap();
        let (ctx, _) = sm
            .push_dialogue(&t, &s, "second message", "reality", None)
            .await
            .expect("archived push must succeed");
        assert_eq!(
            ctx.recent_messages,
            vec!["second message".to_string()],
            "falls back to a rolling window"
        );
        assert!(ctx.summary.is_none());
        assert!(ctx.warnings.iter().any(|w| w.contains("compressor down")));
    }

    /// An embedder only: compression is unavailable *by configuration* (no
    /// chat model), so no compression call can even be made.
    struct NoChat;
    #[async_trait::async_trait]
    impl Embedder for NoChat {
        async fn embed_text(&self, _t: &str) -> Result<Vec<f32>> {
            Ok(vec![0.5, 0.1, 0.0, 0.0])
        }
    }

    /// Without a chat LLM the buffer is a rolling window of the newest
    /// `keep_recent` messages: no compression call, no summary, no warning.
    #[tokio::test]
    async fn without_chat_llm_buffer_is_a_rolling_window() {
        let conn = init_db(None as Option<&String>).unwrap();
        init_schema(&conn, 4).unwrap();
        let llm = Arc::new(NoChat);
        let sm = SessionManager::new(
            Arc::new(SqliteMemoryRepository::new(conn)),
            llm.clone(),
            None, // no chat model
            5,    // tiny token threshold: every push overflows
            2,
        );
        let (t, s) = (TenantId("t".into()), SessionId("s".into()));
        let mut last = None;
        for msg in [
            "message one",
            "message two",
            "message three",
            "message four",
        ] {
            last = Some(
                sm.push_dialogue(&t, &s, msg, "reality", None)
                    .await
                    .unwrap()
                    .0,
            );
        }
        let ctx = last.unwrap();
        assert_eq!(ctx.recent_messages, vec!["message three", "message four"]);
        assert!(ctx.summary.is_none());
        assert!(ctx.warnings.is_empty(), "{:?}", ctx.warnings);
    }

    /// Two tenants using the same session id get separate buffers.
    #[tokio::test]
    async fn sessions_are_isolated_per_tenant() {
        let sm = manager(1_000_000, 10);
        let s = SessionId("default".into());
        sm.push_dialogue(&TenantId("a".into()), &s, "secret of a", "reality", None)
            .await
            .unwrap();
        let (ctx, _) = sm
            .push_dialogue(&TenantId("b".into()), &s, "hello from b", "reality", None)
            .await
            .unwrap();
        assert_eq!(ctx.recent_messages, vec!["hello from b".to_string()]);
        assert_eq!(sm.session_count(), 2);
    }
}
