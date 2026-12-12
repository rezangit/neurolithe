use crate::domain::ports::{ChatModel, Embedder, ExtractedFact, Models};
use crate::infrastructure::config::{LlmConfig, LlmProvider};
use anyhow::{Result, anyhow};
use reqwest::{Client, RequestBuilder};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;

// ==========================================
// HTTP plumbing shared by every provider
// ==========================================

/// TCP/TLS connect timeout for provider calls. Short: an unreachable host should
/// fail fast rather than hold the serial MCP loop (DEV-5 / SEC-11).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Upstream error bodies are truncated to this many characters before they are
/// wrapped into an error that may reach an MCP client or a log (SEC-09).
const MAX_ERROR_BODY_CHARS: usize = 300;

/// Build the one HTTP client every provider shares (connection pool + TLS
/// session reuse), with a connect timeout and a total per-request timeout so a
/// hung provider can never freeze the process (DEV-5 / SEC-11).
pub fn build_http_client(request_timeout: Duration) -> Client {
    Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(request_timeout)
        .build()
        // Builder only fails on TLS backend init; fall back to defaults rather
        // than abort (the timeouts are then enforced by the caller's budget).
        .unwrap_or_else(|_| Client::new())
}

/// Truncate an upstream body to [`MAX_ERROR_BODY_CHARS`], collapsing whitespace
/// so a multi-line HTML error page stays a one-liner.
fn truncate_for_error(body: &str) -> String {
    let flat: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= MAX_ERROR_BODY_CHARS {
        flat
    } else {
        let head: String = flat.chars().take(MAX_ERROR_BODY_CHARS).collect();
        format!("{head}… [truncated]")
    }
}

/// A transport error with the request URL stripped — reqwest's `Display`
/// includes the URL, which for some providers carried credentials and in all
/// cases leaks endpoint details to the MCP client (SEC-08 / SEC-09).
fn transport_error(provider: &str, e: reqwest::Error) -> anyhow::Error {
    let kind = if e.is_timeout() {
        " (timed out)"
    } else if e.is_connect() {
        " (connection failed)"
    } else {
        ""
    };
    anyhow!("{provider} request failed{kind}: {}", e.without_url())
}

/// Send a request and return the JSON body, mapping every failure to a
/// sanitized error: URL stripped, status included, body truncated.
async fn send_json(provider: &str, request: RequestBuilder) -> Result<serde_json::Value> {
    let resp = request
        .send()
        .await
        .map_err(|e| transport_error(provider, e))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!(
            "{provider} API error ({status}): {}",
            truncate_for_error(&body)
        ));
    }
    resp.json().await.map_err(|e| transport_error(provider, e))
}

// ==========================================
// API keys
// ==========================================

/// Environment variables consulted (in order) for a provider's API key.
///
/// `custom` deliberately reads **only** `NEUROLITHE_API_KEY`: its `base_url`
/// can point anywhere (OpenRouter, a LAN box, plain HTTP), so it must never
/// pick up — and forward — a real `OPENAI_API_KEY` (SEC-09). Vertex uses
/// service-account auth, not a key.
pub fn api_key_env_vars(provider: &LlmProvider) -> &'static [&'static str] {
    match provider {
        LlmProvider::Openai => &["OPENAI_API_KEY", "NEUROLITHE_API_KEY"],
        LlmProvider::Gemini => &["GEMINI_API_KEY", "NEUROLITHE_API_KEY"],
        LlmProvider::Anthropic => &["ANTHROPIC_API_KEY", "NEUROLITHE_API_KEY"],
        LlmProvider::Custom => &["NEUROLITHE_API_KEY"],
        LlmProvider::Vertex | LlmProvider::Local | LlmProvider::None => &[],
    }
}

/// Whether a provider cannot work without an API key. `custom` endpoints are
/// often local (Ollama, LM Studio) and keyless; Vertex authenticates via
/// `GOOGLE_APPLICATION_CREDENTIALS`.
fn key_required(provider: &LlmProvider) -> bool {
    matches!(
        provider,
        LlmProvider::Openai | LlmProvider::Gemini | LlmProvider::Anthropic
    )
}

/// Resolve a provider's API key via `lookup` (the process env in production,
/// a map in tests). Empty values count as missing.
pub fn resolve_api_key(
    provider: &LlmProvider,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    api_key_env_vars(provider)
        .iter()
        .filter_map(|name| lookup(name))
        .map(|v| v.trim().to_string())
        .find(|v| !v.is_empty())
}

/// Stand-in for an embedder that can't run (its API key is missing, or it
/// failed to build). Every call fails with a short, actionable message
/// instead of sending a fake key upstream (the old `dummy_key` fallback,
/// QA-10 / DEV-13). Introspection never embeds, so it keeps working.
///
/// A missing *chat* model needs no stand-in: it is simply `None` (see
/// [`Models`]).
struct UnconfiguredEmbedder {
    message: String,
}

/// Prefix of every "no chat model" error, so callers/tests can recognise it.
pub use crate::domain::ports::LLM_NOT_CONFIGURED;

impl UnconfiguredEmbedder {
    fn for_provider(provider: &LlmProvider) -> Self {
        Self {
            message: missing_key_message("embedding", provider),
        }
    }
}

#[async_trait::async_trait]
impl Embedder for UnconfiguredEmbedder {
    async fn embed_text(&self, _text: &str) -> Result<Vec<f32>> {
        Err(anyhow!("{}", self.message))
    }

    async fn embedding_dim(&self) -> Result<usize> {
        Err(anyhow!("{}", self.message))
    }
}

/// `LLM not configured: set <VARS> (<role> provider)`.
fn missing_key_message(role: &str, provider: &LlmProvider) -> String {
    let vars = api_key_env_vars(provider).join(" or ");
    format!("{LLM_NOT_CONFIGURED}: set {vars} ({role} provider)")
}

/// An embedder labelled with the configured `"<provider>:<model>"`, the
/// identity recorded in store metadata.
struct IdentifiedEmbedder {
    inner: Arc<dyn Embedder>,
    id: String,
}

#[async_trait::async_trait]
impl Embedder for IdentifiedEmbedder {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        self.inner.embed_text(text).await
    }

    async fn embedding_dim(&self) -> Result<usize> {
        self.inner.embedding_dim().await
    }

    fn embedding_model_id(&self) -> String {
        self.id.clone()
    }
}

// ==========================================
// Factory
// ==========================================

/// The assembled models plus any startup warnings (missing keys, keys sent in
/// clear text) for the caller to log.
pub struct ModelSetup {
    pub models: Models,
    pub warnings: Vec<String>,
}

/// Build the models: a chat model (optional) and an embedder, possibly from
/// different providers. Chat uses `config.provider`/`config.model`/
/// `config.base_url`; embeddings use `config.effective_embedding_provider()` /
/// `config.embedding_model` / `config.embedding_base_url` (falling back to
/// `base_url`). This lets chat run on Claude (which has no embeddings
/// endpoint) while embeddings run on Vertex/Google/OpenAI/local.
///
/// Keys are resolved through `lookup` (pass `|k| std::env::var(k).ok()`). A
/// missing key does **not** abort startup: the chat model is then `None`
/// (the no-chat mode), or the embedder an [`UnconfiguredEmbedder`], and a
/// warning is returned. Both share one HTTP client with timeouts.
pub fn create_models(config: &LlmConfig, lookup: &dyn Fn(&str) -> Option<String>) -> ModelSetup {
    let http = build_http_client(Duration::from_secs(config.request_timeout_secs));
    let mut warnings = Vec::new();

    let chat_provider = &config.provider;
    let chat_key = resolve_api_key(chat_provider, lookup);
    let chat: Option<Arc<dyn ChatModel>> = if !chat_provider.is_chat() {
        // `none` (the default) or a misplaced `local`: store-and-search mode.
        warnings.push(format!(
            "{LLM_NOT_CONFIGURED} (llm.provider = \"none\") — memory is stored and searched, \
             but fact extraction, compression and summaries are skipped"
        ));
        None
    } else if key_required(chat_provider) && chat_key.is_none() {
        warnings.push(format!(
            "{} — fact extraction and compression are skipped",
            missing_key_message("chat", chat_provider)
        ));
        None
    } else {
        build_chat_model(config, http.clone(), chat_key.clone())
    };

    let embed_provider = config.effective_embedding_provider();
    let embed_key = resolve_api_key(embed_provider, lookup);
    let embed_base_url = config
        .embedding_base_url
        .clone()
        .or_else(|| config.base_url.clone());
    let embedder: Arc<dyn Embedder> = if key_required(embed_provider) && embed_key.is_none() {
        let stub = UnconfiguredEmbedder::for_provider(embed_provider);
        warnings.push(format!(
            "{} — storing and searching memory will fail",
            stub.message
        ));
        Arc::new(stub)
    } else {
        match build_embedder(config, http, embed_key.clone(), embed_base_url.clone()) {
            Ok(client) => client,
            Err(e) => {
                let message = format!("embedder unavailable: {e:#}");
                warnings.push(format!(
                    "{message} — storing and searching memory will fail"
                ));
                Arc::new(UnconfiguredEmbedder { message })
            }
        }
    };
    let embedder: Arc<dyn Embedder> = Arc::new(IdentifiedEmbedder {
        inner: embedder,
        id: embedding_model_id(config),
    });

    // SEC-09: a key sent to a non-TLS, non-loopback endpoint travels in clear.
    // Only openai/custom honour a base URL; anthropic/gemini/vertex ignore it,
    // so checking their key against `base_url` would warn about a request that
    // never happens (REV-7).
    let pairs = [
        (chat_provider, &chat_key, &config.base_url),
        (embed_provider, &embed_key, &embed_base_url),
    ];
    for (provider, key, url) in pairs {
        if uses_base_url(provider)
            && let (Some(_), Some(url)) = (key, url)
            && is_plaintext_remote(url)
        {
            warnings.push(format!(
                "an API key will be sent over plain HTTP to {url}; use https"
            ));
        }
    }

    ModelSetup {
        models: Models::new(embedder, chat),
        warnings,
    }
}

/// Stable identity of the configured embedder, `"<provider>:<model>"` (e.g.
/// `local:bge-small-en-v1.5`, `openai:text-embedding-3-small`). Local model
/// names are canonicalised so two spellings of one model compare equal.
pub fn embedding_model_id(config: &LlmConfig) -> String {
    let provider = config.effective_embedding_provider();
    let model = config.embedding_model.trim();
    #[cfg(feature = "local-embeddings")]
    if *provider == LlmProvider::Local
        && let Ok(spec) = crate::infrastructure::local_embed::resolve_model(model)
    {
        return format!("local:{}", spec.name);
    }
    format!("{}:{model}", provider_name(provider))
}

/// The config spelling of a provider (matches `serde(rename_all = "lowercase")`).
pub fn provider_name(provider: &LlmProvider) -> &'static str {
    match provider {
        LlmProvider::Openai => "openai",
        LlmProvider::Gemini => "gemini",
        LlmProvider::Anthropic => "anthropic",
        LlmProvider::Custom => "custom",
        LlmProvider::Vertex => "vertex",
        LlmProvider::Local => "local",
        LlmProvider::None => "none",
    }
}

/// Providers whose requests go to the configured `base_url`.
fn uses_base_url(provider: &LlmProvider) -> bool {
    matches!(provider, LlmProvider::Openai | LlmProvider::Custom)
}

/// Plain `http` to a host that is not loopback. Parsed with `reqwest::Url`, so
/// scheme case (`HTTP://`), IPv6 literals (`[::1]`), the whole 127/8 block and
/// `localhost` in any case are all handled (REV-7). An unparseable URL is not
/// judged here (the request itself will fail loudly).
fn is_plaintext_remote(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if parsed.scheme() != "http" {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    // IPv6 literals come back bracketed (`[::1]`).
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let local = host.eq_ignore_ascii_case("localhost")
        || bare
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    !local
}

/// Default Vertex AI region when `embedding_location` is unset. `us-central1`
/// serves `text-embedding-004`; the `global` endpoint does not host it.
const DEFAULT_VERTEX_LOCATION: &str = "us-central1";

/// The chat model for `config.provider` (a chat provider; see
/// [`LlmProvider::is_chat`]).
fn build_chat_model(
    config: &LlmConfig,
    http: Client,
    api_key: Option<String>,
) -> Option<Arc<dyn ChatModel>> {
    Some(match config.provider {
        LlmProvider::Openai | LlmProvider::Custom => Arc::new(OpenAiClient::new(
            http,
            api_key,
            config.model.clone(),
            config.embedding_model.clone(),
            config.base_url.clone(),
        )),
        LlmProvider::Gemini => Arc::new(GeminiClient::new(
            http,
            api_key.unwrap_or_default(),
            config.model.clone(),
            config.embedding_model.clone(),
        )),
        LlmProvider::Anthropic => Arc::new(AnthropicClient::new(
            http,
            api_key.unwrap_or_default(),
            config.model.clone(),
        )),
        // Not chat providers (config validation rejects `vertex` and `local`
        // here at startup): no chat model.
        LlmProvider::Vertex | LlmProvider::Local | LlmProvider::None => return None,
    })
}

/// The embedder for `config.effective_embedding_provider()`. Anthropic has no
/// embeddings API and `none` is no embedder: config validation rejects both
/// at startup; here they are an error too, never a client that fails later.
fn build_embedder(
    config: &LlmConfig,
    http: Client,
    api_key: Option<String>,
    base_url: Option<String>,
) -> Result<Arc<dyn Embedder>> {
    Ok(match config.effective_embedding_provider() {
        LlmProvider::Openai | LlmProvider::Custom => Arc::new(OpenAiClient::new(
            http,
            api_key,
            config.model.clone(),
            config.embedding_model.clone(),
            base_url,
        )),
        LlmProvider::Gemini => Arc::new(GeminiClient::new(
            http,
            api_key.unwrap_or_default(),
            config.model.clone(),
            config.embedding_model.clone(),
        )),
        LlmProvider::Vertex => {
            Arc::new(vertex_client(config, http, config.embedding_model.clone()))
        }
        LlmProvider::Local => build_local_embedder(config)?,
        LlmProvider::Anthropic => {
            return Err(anyhow!(
                "llm.embedding_provider resolves to \"anthropic\", which has no embeddings API"
            ));
        }
        LlmProvider::None => {
            return Err(anyhow!(
                "llm.embedding_provider = \"none\": memory needs an embedder (use \"local\")"
            ));
        }
    })
}

#[cfg(feature = "local-embeddings")]
fn build_local_embedder(config: &LlmConfig) -> Result<Arc<dyn Embedder>> {
    let dir = config
        .models_dir
        .clone()
        .ok_or_else(|| anyhow!("model cache dir not set (llm.models_dir must be <home>/models)"))?;
    Ok(Arc::new(
        crate::infrastructure::local_embed::LocalEmbedder::new(&config.embedding_model, dir)?,
    ))
}

#[cfg(not(feature = "local-embeddings"))]
fn build_local_embedder(_config: &LlmConfig) -> Result<Arc<dyn Embedder>> {
    Err(anyhow!(
        "llm.embedding_provider = \"local\" needs a build with the `local-embeddings` feature"
    ))
}

/// Construct a `VertexClient` from the config's project/location, defaulting the
/// region to `us-central1`.
fn vertex_client(config: &LlmConfig, http: Client, model: String) -> VertexClient {
    VertexClient::new(
        http,
        model,
        config.embedding_project.clone().unwrap_or_default(),
        config
            .embedding_location
            .clone()
            .unwrap_or_else(|| DEFAULT_VERTEX_LOCATION.to_string()),
    )
}

// ==========================================
// Prompts (shared by every chat provider)
// ==========================================

fn extraction_prompt(
    valid_ccls: &[crate::domain::models::CclDefinition],
    options: &crate::domain::ports::ExtractionOptions,
) -> String {
    let ccl_descriptions = valid_ccls
        .iter()
        .map(|c| format!("- '{}' ({})", c.name, c.description))
        .collect::<Vec<_>>()
        .join("\n");
    let answered = if options.questions {
        "When the new message answers an earlier question, the answer is the fact, and the question \
belongs in its \"questions\"."
    } else {
        "When the new message answers an earlier question, the answer is the fact."
    };
    let questions = if options.questions {
        "
            Questions: for each fact, write 2 or 3 short questions it answers, as someone looking for \
it later would ask them. At least one asks at the level of the kind of thing the fact is: a plan, \
hobby, preference, trait, reason, event, job, possession or relationship (\"What are Ana's \
hobbies?\", \"What does Ben's son like?\", \"Why did Ana move?\"). One asks about its specifics, \
in words other than the fact's own where you can. When the new message replies to an earlier turn, \
include the question it replied to, rephrased to stand on its own. Never write a question that would \
fit many unrelated facts (\"What did Ana share?\", \"What photo did Ben show?\")."
    } else {
        ""
    };
    let questions_field = if options.questions {
        "\"questions\": [\"...\"], "
    } else {
        ""
    };

    format!("
            You extract memories from one turn of a conversation, so that they can be found later \
by someone asking about it.
            The input gives the message date, sometimes the entities already known, sometimes the \
earlier turns of the conversation (context only), and the new message. Extract facts from the NEW \
MESSAGE only; use the earlier turns just to understand it (who \"she\" is, what \"it\" or \"there\" \
refers to).
            Extract everything worth remembering that the new message states or shows: events and what \
happened at them, plans, decisions, reasons and purposes, feelings and opinions, descriptions and \
details (names, places, numbers, colours, titles, items), preferences, relationships and identities.
            A reply that reacts to something often states a fact about it. \"Love that green jacket! \
Is it for hiking?\" says the jacket is green. \"That fundraiser sounds great, supporting the food \
bank matters\" says what the fundraiser is for. \"What a cute drawing of a fox\" says what the \
drawing shows. Record such a property, object, purpose or opinion as a fact about the thing reacted \
to, and name whose opinion it is. Skip only a message with no content of its own: a bare question, a \
greeting, thanks, or agreement that adds nothing (\"Wow!\", \"Why that one?\").
            Never record the speech act itself (\"Ana asked Ben about his trip\", \"Ben told Ana about \
his job\"): record what was said. {answered}
            Who took part: name as taking part in an event or activity only the people the message \
says took part. \"I went\" is the speaker alone; \"we went\" is the speaker and whoever \"we\" are \
in the message or its context. The person being told is not a participant unless the message says \
so: \"Ana: I visited a café last weekend\" said to Ben is a fact about Ana, not about Ana and Ben.
            Write each fact as one self-contained sentence that makes sense on its own: name the people \
involved (never \"I\", \"he\", \"she\" or \"they\"; the speaker is named before the colon in a \
message such as \"Ana: ...\"), keep the specific details, and do not invent anything the message \
does not say.
            Time: when a fact has a time expression, relative (\"yesterday\", \"two weekends ago\", \
\"this past weekend\", \"last summer\") or absolute (\"in May\", \"June 14th\", \"2020\"), keep it \
in the fact as said and copy it, word for word, into \"when\". Do not work out dates yourself: they \
are computed from the message date. \"when\" is null when the fact has no time expression.{questions}
            Entities: in \"relationships\", list the people and the specific things the fact \
mentions that a later message could mention again: a person; a group of people (\"Ana's kids\", \
\"Ana's family\", a team or club); a place (\"Pine Lake\", \"the science museum\"); an \
organization; an event or outing (\"Ana's road trip\", \"the charity 5K\", \"Ben's birthday \
party\"); an activity (\"pottery\", \"kayaking\"); a title of a book, song, film or game; an object \
someone owns, made or wants (\"Ana's violin\", \"the clay owl\"); a pet. List every one of them, \
not only the people or the family: a fact about a kayaking trip to Pine Lake with the kids lists the \
kids, kayaking and Pine Lake. Use the same name each time the same event or thing comes up. Include \
the person the fact is about. Do not list a description of a photo or picture, an abstract phrase \
(\"family time\", \"support\", \"special moments\"), or a restatement of the fact. A fact with \
nothing of that kind lists only its people.
            Entity names: \"target_entity\" is the shortest name that identifies it. A group or thing \
that belongs to someone takes its owner's name (\"Ana's kids\", not \"kids\", when whose kids is \
known; \"Ana's family\", not \"family\"). \"The kids\", \"our family\" or \"we\" said by Ana \
are Ana's (\"Ana's kids\", \"Ana's family\"), not those of someone she mentions. When the input lists \
known entities and one of them means \
the same thing, use its name exactly as listed; write a new name only when none fits. Never use a \
known name for a different person or thing because the names look alike.
            \"type\" is one of person, group, place, organization, event, activity, topic, thing. \
\"relation\" is one of about, did, attended, visited, made, owns, likes, dislikes, plans, \
located_in, member_of, works_at, with, related_to; \"label\" is the relation in a few words of your \
own (\"went camping with\"). \"valid_from\" and \"valid_until\" are YYYY-MM-DD dates only when the \
message gives them, else null.
            The available Cognitive Context Layers (CCL) are:
{ccl_descriptions}
            You MUST assign a valid 'ccl' to each fact and relationship based on these definitions.
            Return format: {{\"facts\": [{{\"fact\": \"...\", \"ccl\": \"reality\", \"tags\": [...], {questions_field}\"when\": \"... or null\", \"relationships\": [{{\"target_entity\": \"...\", \"type\": \"person\", \"relation\": \"about\", \"label\": \"...\", \"ccl\": \"reality\", \"valid_from\": null, \"valid_until\": null}}]}}]}}
            If no facts are present, return {{\"facts\": []}}.
            Output ONLY valid JSON.
        ")
}

/// System prompt of `fact_questions` (the `neurolithe enrich` backfill).
const QUESTIONS_SYSTEM: &str = "You make stored facts findable. The input may give the \
conversation turn the facts were taken from (with its date and earlier turns, for context), then \
numbered facts. For each fact, write 2 or 3 short questions it answers, as someone looking for it \
later would ask them. At least one asks at the level of the kind of thing the fact is (a plan, \
hobby, preference, trait, reason, event, job, possession or relationship: \"What are Ana's \
hobbies?\"); one asks about its specifics, in words other than the fact's own where you can. When \
the turn replies to an earlier question, include that question, rephrased to stand on its own. \
Never write a question that would fit many unrelated facts (\"What did Ana share?\"). Return ONLY \
JSON: {\"questions\": [[\"...\", \"...\"], ...]}, one list per fact, in the facts' order.";

/// Parse `{"questions": [[...], ...]}` out of a model reply; a list that is
/// not an array of strings reads as empty.
fn parse_questions(json_text: &str) -> Result<Vec<Vec<String>>> {
    let parsed = first_json_value(json_text)
        .map_err(|e| anyhow!("model returned invalid JSON for fact questions: {e}"))?;
    let lists = parsed["questions"]
        .as_array()
        .ok_or_else(|| anyhow!("model reply has no \"questions\" array"))?;
    Ok(lists
        .iter()
        .map(|l| {
            l.as_array()
                .map(|qs| {
                    qs.iter()
                        .filter_map(|q| q.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect())
}

const CONCEPT_SYSTEM: &str = "You organize a personal archive of documents into branches. \
The input lists the archive's existing branches, sometimes the branch the group sits in now, then \
a group of similar documents (title and the start of each summary). Propose ONE new branch for \
this group: a short name (one to three plain words, lowercase, no slashes), a one-sentence \
description of what belongs there, and 3 to 5 examples: kinds of document the branch holds, \
written generically (\"grocery receipt\", not a shop's name), specific to this group rather \
than forms every branch sees (avoid bare \"receipt\", \"invoice\", \"letter\"). Describe what \
the documents are about, not their layout. Do not reuse an existing branch's name. Leave out \
people's names, addresses, account numbers and other personal details. Return ONLY JSON: \
{\"name\": \"...\", \"description\": \"...\", \"examples\": [\"...\", ...]}.";

/// Parse a concept draft out of a model reply.
fn parse_concept(json_text: &str) -> Result<crate::domain::growth::ConceptDraft> {
    let parsed = first_json_value(json_text)
        .map_err(|e| anyhow!("model returned invalid JSON for a concept: {e}"))?;
    let draft: crate::domain::growth::ConceptDraft = serde_json::from_value(parsed)
        .map_err(|e| anyhow!("model reply is not a concept draft: {e}"))?;
    anyhow::ensure!(
        !draft.name.trim().is_empty() && !draft.description.trim().is_empty(),
        "model returned a concept without a name or description"
    );
    Ok(draft)
}

/// System prompt of `document_subjects` (see `domain::subjects`).
const SUBJECTS_SYSTEM: &str = "You index a personal archive of documents (receipts, invoices, \
letters, forms, statements). Given a document's title and summary, list the specific people, \
organizations, places and things it is about or that are parties to it, so documents about the \
same subject can be found together: the people named (full name as written), the merchant, \
company, bank, clinic, school, landlord or agency, the place (a city, a street address, a \
venue), and a specific named thing (a vehicle model, a product line, a property). Name each the \
way it would be written everywhere: a merchant's name without its branch or store number, a \
person's full name. Never list generic words (receipt, invoice, payment, customer), amounts, \
dates, account, card, policy or ID numbers, phone numbers or email addresses. At most 10, most \
central first; none when the document names none. Return ONLY JSON: {\"subjects\": [{\"name\": \
\"...\", \"type\": \"person|organization|place|thing|event\"}]}";

/// Parse `{"subjects": [{"name", "type"}, ...]}` out of a model reply; an
/// entry that is not an object with a name is skipped.
fn parse_subjects(json_text: &str) -> Result<Vec<crate::domain::subjects::SubjectDraft>> {
    let parsed = first_json_value(json_text)
        .map_err(|e| anyhow!("model returned invalid JSON for document subjects: {e}"))?;
    let list = parsed
        .get("subjects")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("model reply has no subjects list"))?;
    Ok(list
        .iter()
        .filter_map(|v| serde_json::from_value(v.clone()).ok())
        .collect())
}

const CCL_DESCRIPTION_SYSTEM: &str = "You are a helpful assistant. Generate a generic one-line description for the conceptual memory layer requested.";

fn ccl_description_prompt(ccl_name: &str, context: &str) -> String {
    format!(
        "Generate a generic one-line description for the conceptual memory layer '{}' based on the following context:\n{}",
        ccl_name, context
    )
}

const COMPRESS_SYSTEM: &str = "Compress the following conversation into a dense, factual summary. Preserve all key facts, decisions, and context. Remove filler and redundancy. Output only the summary text.";

/// The first JSON value in a model reply, ignoring whatever follows it (a
/// model sometimes adds a note, or a second object, after the JSON asked for).
fn first_json_value(text: &str) -> serde_json::Result<serde_json::Value> {
    let start = text.find(['{', '[']).unwrap_or(0);
    serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<serde_json::Value>()
        .next()
        .unwrap_or_else(|| serde_json::from_str(""))
}

/// Parse `{"facts": [...]}` out of a model reply.
fn parse_facts(json_text: &str) -> Result<Vec<ExtractedFact>> {
    let parsed = first_json_value(json_text)
        .map_err(|e| anyhow!("model returned invalid JSON for fact extraction: {e}"))?;
    Ok(serde_json::from_value(parsed["facts"].clone())?)
}

// ==========================================
// OpenAI Client (also handles custom URLs)
// ==========================================
pub struct OpenAiClient {
    client: Client,
    /// `None` for keyless local endpoints (Ollama): no Authorization header.
    api_key: Option<String>,
    model: String,
    embedding_model: String,
    base_url: String,
}

impl OpenAiClient {
    pub fn new(
        client: Client,
        api_key: Option<String>,
        model: String,
        embedding_model: String,
        base_url: Option<String>,
    ) -> Self {
        Self {
            client,
            api_key,
            model,
            embedding_model,
            base_url: base_url.unwrap_or_else(|| "https://api.openai.com/v1".to_string()),
        }
    }

    fn post(&self, path: &str) -> RequestBuilder {
        let url = format!("{}/{}", self.base_url.trim_end_matches('/'), path);
        let mut rb = self
            .client
            .post(url)
            .header("HTTP-Referer", "https://neurolithe.com")
            .header("X-Title", "NeuroLithe");
        if let Some(key) = &self.api_key {
            rb = rb.bearer_auth(key);
        }
        rb
    }

    async fn chat(&self, payload: serde_json::Value) -> Result<String> {
        let resp_json = send_json("OpenAI", self.post("chat/completions").json(&payload)).await?;
        Ok(resp_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string())
    }
}

#[async_trait::async_trait]
impl ChatModel for OpenAiClient {
    async fn extract_facts(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
    ) -> Result<Vec<ExtractedFact>> {
        self.extract_facts_with(dialogue, valid_ccls, &Default::default())
            .await
    }

    async fn extract_facts_with(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
        options: &crate::domain::ports::ExtractionOptions,
    ) -> Result<Vec<ExtractedFact>> {
        let content = self
            .chat(json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": extraction_prompt(valid_ccls, options)},
                    {"role": "user", "content": dialogue}
                ],
                "response_format": {"type": "json_object"}
            }))
            .await?;
        let content = if content.trim().is_empty() {
            "{\"facts\": []}"
        } else {
            content.as_str()
        };
        parse_facts(content)
    }

    async fn generate_ccl_description(&self, ccl_name: &str, context: &str) -> Result<String> {
        let content = self
            .chat(json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": CCL_DESCRIPTION_SYSTEM},
                    {"role": "user", "content": ccl_description_prompt(ccl_name, context)}
                ]
            }))
            .await?;
        Ok(content.trim().to_string())
    }

    async fn compress_context(&self, messages: &str) -> Result<String> {
        self.chat(json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": COMPRESS_SYSTEM},
                {"role": "user", "content": messages}
            ]
        }))
        .await
    }

    async fn fact_questions(&self, input: &str) -> Result<Vec<Vec<String>>> {
        let content = self
            .chat(json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": QUESTIONS_SYSTEM},
                    {"role": "user", "content": input}
                ],
                "response_format": {"type": "json_object"}
            }))
            .await?;
        parse_questions(&content)
    }

    async fn document_subjects(
        &self,
        input: &str,
    ) -> Result<Vec<crate::domain::subjects::SubjectDraft>> {
        let content = self
            .chat(json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SUBJECTS_SYSTEM},
                    {"role": "user", "content": input}
                ],
                "response_format": {"type": "json_object"}
            }))
            .await?;
        parse_subjects(&content)
    }

    async fn describe_concept(&self, input: &str) -> Result<crate::domain::growth::ConceptDraft> {
        let content = self
            .chat(json!({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": CONCEPT_SYSTEM},
                    {"role": "user", "content": input}
                ],
                "response_format": {"type": "json_object"}
            }))
            .await?;
        parse_concept(&content)
    }
}

#[async_trait::async_trait]
impl Embedder for OpenAiClient {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let payload = json!({
            "model": self.embedding_model,
            "input": text
        });
        let resp_json = send_json("OpenAI", self.post("embeddings").json(&payload)).await?;
        let embedding: Vec<f32> = serde_json::from_value(resp_json["data"][0]["embedding"].clone())
            .map_err(|e| anyhow!("OpenAI embeddings: unexpected response shape: {e}"))?;
        Ok(embedding)
    }
}

// ==========================================
// Google Gemini Client
// ==========================================
const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

pub struct GeminiClient {
    client: Client,
    api_key: String,
    model: String,
    embedding_model: String,
    base_url: String,
}

impl GeminiClient {
    pub fn new(client: Client, api_key: String, model: String, embedding_model: String) -> Self {
        Self {
            client,
            api_key,
            model,
            embedding_model,
            base_url: GEMINI_BASE_URL.to_string(),
        }
    }

    /// POST `models/{model}:{method}`. The key travels in the
    /// `x-goog-api-key` header — never in the `?key=` query string, where it
    /// leaked into reqwest error text, logs, and MCP replies (DEV-14 / SEC-08).
    fn post(&self, model: &str, method: &str) -> RequestBuilder {
        self.client
            .post(format!("{}/models/{model}:{method}", self.base_url))
            .header("x-goog-api-key", &self.api_key)
    }

    async fn generate(&self, payload: serde_json::Value) -> Result<String> {
        let resp_json = send_json(
            "Gemini",
            self.post(&self.model, "generateContent").json(&payload),
        )
        .await?;
        Ok(resp_json["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string())
    }
}

#[async_trait::async_trait]
impl ChatModel for GeminiClient {
    async fn extract_facts(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
    ) -> Result<Vec<ExtractedFact>> {
        self.extract_facts_with(dialogue, valid_ccls, &Default::default())
            .await
    }

    async fn extract_facts_with(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
        options: &crate::domain::ports::ExtractionOptions,
    ) -> Result<Vec<ExtractedFact>> {
        let content = self
            .generate(json!({
                "system_instruction": {
                    "parts": [{"text": extraction_prompt(valid_ccls, options)}]
                },
                "contents": [{
                    "parts": [{"text": dialogue}]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }))
            .await?;
        let content = if content.trim().is_empty() {
            "{\"facts\": []}"
        } else {
            content.as_str()
        };
        parse_facts(content)
    }

    async fn generate_ccl_description(&self, ccl_name: &str, context: &str) -> Result<String> {
        let content = self
            .generate(json!({
                "system_instruction": {
                    "parts": [{"text": CCL_DESCRIPTION_SYSTEM}]
                },
                "contents": [{
                    "parts": [{"text": ccl_description_prompt(ccl_name, context)}]
                }]
            }))
            .await?;
        Ok(content.trim().to_string())
    }

    async fn compress_context(&self, messages: &str) -> Result<String> {
        self.generate(json!({
            "system_instruction": {
                "parts": [{"text": COMPRESS_SYSTEM}]
            },
            "contents": [{
                "parts": [{"text": messages}]
            }]
        }))
        .await
    }

    async fn fact_questions(&self, input: &str) -> Result<Vec<Vec<String>>> {
        let content = self
            .generate(json!({
                "system_instruction": {
                    "parts": [{"text": QUESTIONS_SYSTEM}]
                },
                "contents": [{
                    "parts": [{"text": input}]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }))
            .await?;
        parse_questions(&content)
    }

    async fn document_subjects(
        &self,
        input: &str,
    ) -> Result<Vec<crate::domain::subjects::SubjectDraft>> {
        let content = self
            .generate(json!({
                "system_instruction": {
                    "parts": [{"text": SUBJECTS_SYSTEM}]
                },
                "contents": [{
                    "parts": [{"text": input}]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }))
            .await?;
        parse_subjects(&content)
    }

    async fn describe_concept(&self, input: &str) -> Result<crate::domain::growth::ConceptDraft> {
        let content = self
            .generate(json!({
                "system_instruction": {
                    "parts": [{"text": CONCEPT_SYSTEM}]
                },
                "contents": [{
                    "parts": [{"text": input}]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }))
            .await?;
        parse_concept(&content)
    }
}

#[async_trait::async_trait]
impl Embedder for GeminiClient {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let payload = json!({
            "model": format!("models/{}", self.embedding_model),
            "content": {
                "parts": [{"text": text}]
            }
        });
        let resp_json = send_json(
            "Gemini",
            self.post(&self.embedding_model, "embedContent")
                .json(&payload),
        )
        .await?;
        let embedding: Vec<f32> = serde_json::from_value(resp_json["embedding"]["values"].clone())
            .map_err(|e| anyhow!("Gemini embeddings: unexpected response shape: {e}"))?;
        Ok(embedding)
    }
}

// ==========================================
// Anthropic Client
// ==========================================

const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";

/// Return the text of the first `text` content block in an Anthropic Messages
/// response. Claude 4.6+ models (incl. Sonnet 5) can emit a `thinking` block at
/// index 0, so indexing `content[0].text` is unsafe — scan for the text block
/// instead. (We also disable thinking on these requests, but this keeps parsing
/// robust regardless of model/config.)
fn anthropic_first_text(resp_json: &serde_json::Value) -> String {
    resp_json["content"]
        .as_array()
        .and_then(|blocks| blocks.iter().find(|b| b["type"] == "text"))
        .and_then(|b| b["text"].as_str())
        .unwrap_or("")
        .to_string()
}

/// The outermost `{…}` span of a chatty model reply, if there is a well-ordered
/// one. Replaces an unchecked slice that panicked when a `}` preceded the first
/// `{` (e.g. `"} sorry {"`) — DEV-6.
fn extract_json_object(content: &str) -> Option<&str> {
    let start = content.find('{')?;
    let end = content.rfind('}')?;
    (end > start).then(|| &content[start..=end])
}

/// Output-token ceiling for **document summarization** (`compress_context`).
///
/// The old value (1024, shared with fact extraction) truncated long-document
/// summaries mid-word around ~2,500 chars — losing the decision-relevant tail
/// of multi-page reports (field-report §2). A summary is a bounded artifact, so
/// a generous cap (well within Sonnet's output limit) lets it complete; short
/// inputs stop early on their own and cost nothing extra.
const COMPRESS_MAX_TOKENS: u32 = 8192;

/// Output-token ceiling for the small calls (CCL descriptions) whose
/// responses are inherently short.
const SHORT_MAX_TOKENS: u32 = 1024;

/// Output-token ceiling for fact extraction. A detailed turn yields many
/// self-contained facts with relationships; a reply cut off mid-JSON can't be
/// parsed and loses every fact of the turn.
const EXTRACT_MAX_TOKENS: u32 = 4096;

pub struct AnthropicClient {
    client: Client,
    api_key: String,
    model: String,
}

impl AnthropicClient {
    pub fn new(client: Client, api_key: String, model: String) -> Self {
        Self {
            client,
            api_key,
            model,
        }
    }

    /// One Messages call; thinking disabled so the reply is a single `text`
    /// block (Sonnet 5 otherwise runs adaptive thinking first).
    async fn message(&self, system: &str, user: &str, max_tokens: u32) -> Result<String> {
        let payload = json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
            "system": system,
            "messages": [
                {"role": "user", "content": user}
            ]
        });
        let resp_json = send_json(
            "Anthropic",
            self.client
                .post(ANTHROPIC_MESSAGES_URL)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&payload),
        )
        .await?;
        Ok(anthropic_first_text(&resp_json))
    }
}

#[async_trait::async_trait]
impl ChatModel for AnthropicClient {
    async fn extract_facts(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
    ) -> Result<Vec<ExtractedFact>> {
        self.extract_facts_with(dialogue, valid_ccls, &Default::default())
            .await
    }

    async fn extract_facts_with(
        &self,
        dialogue: &str,
        valid_ccls: &[crate::domain::models::CclDefinition],
        options: &crate::domain::ports::ExtractionOptions,
    ) -> Result<Vec<ExtractedFact>> {
        let text = self
            .message(
                &extraction_prompt(valid_ccls, options),
                dialogue,
                EXTRACT_MAX_TOKENS,
            )
            .await?;
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        // Claude may wrap the JSON in prose; take the outermost object.
        let json_text = extract_json_object(&text)
            .ok_or_else(|| anyhow!("Anthropic reply contained no JSON object"))?;
        parse_facts(json_text)
    }

    async fn generate_ccl_description(&self, ccl_name: &str, context: &str) -> Result<String> {
        let text = self
            .message(
                CCL_DESCRIPTION_SYSTEM,
                &ccl_description_prompt(ccl_name, context),
                SHORT_MAX_TOKENS,
            )
            .await?;
        Ok(text.trim().to_string())
    }

    async fn compress_context(&self, messages: &str) -> Result<String> {
        self.message(COMPRESS_SYSTEM, messages, COMPRESS_MAX_TOKENS)
            .await
    }

    async fn fact_questions(&self, input: &str) -> Result<Vec<Vec<String>>> {
        let text = self
            .message(QUESTIONS_SYSTEM, input, EXTRACT_MAX_TOKENS)
            .await?;
        let json_text = extract_json_object(&text)
            .ok_or_else(|| anyhow!("Anthropic reply contained no JSON object"))?;
        parse_questions(json_text)
    }

    async fn document_subjects(
        &self,
        input: &str,
    ) -> Result<Vec<crate::domain::subjects::SubjectDraft>> {
        let text = self
            .message(SUBJECTS_SYSTEM, input, SHORT_MAX_TOKENS)
            .await?;
        let json_text = extract_json_object(&text)
            .ok_or_else(|| anyhow!("Anthropic reply contained no JSON object"))?;
        parse_subjects(json_text)
    }

    async fn describe_concept(&self, input: &str) -> Result<crate::domain::growth::ConceptDraft> {
        let text = self
            .message(CONCEPT_SYSTEM, input, SHORT_MAX_TOKENS)
            .await?;
        let json_text = extract_json_object(&text)
            .ok_or_else(|| anyhow!("Anthropic reply contained no JSON object"))?;
        parse_concept(json_text)
    }
}

// ==========================================
// Google Vertex AI Client (embeddings)
// ==========================================

/// Vertex AI access-token scope.
const VERTEX_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// Google Vertex AI client, used for embeddings. Authenticates with a
/// service-account key via `gcp_auth` (reads `GOOGLE_APPLICATION_CREDENTIALS`),
/// minting short-lived bearer tokens — no API key. Chat methods are unimplemented (use
/// anthropic/gemini/custom for reasoning).
pub struct VertexClient {
    client: Client,
    model: String,
    project: String,
    location: String,
    /// Lazily-initialised token provider, cached so we don't re-read the
    /// service-account key on every embed (the token itself is cached by
    /// `gcp_auth` until near expiry).
    token_provider: tokio::sync::OnceCell<Arc<dyn gcp_auth::TokenProvider>>,
}

impl VertexClient {
    pub fn new(client: Client, model: String, project: String, location: String) -> Self {
        Self {
            client,
            model,
            project,
            location,
            token_provider: tokio::sync::OnceCell::new(),
        }
    }

    /// The Vertex `:predict` embeddings endpoint. `global` uses the unprefixed
    /// host; any other location pins data residency to `{loc}-aiplatform...`
    fn predict_url(&self) -> String {
        let host = if self.location == "global" {
            "aiplatform.googleapis.com".to_string()
        } else {
            format!("{}-aiplatform.googleapis.com", self.location)
        };
        format!(
            "https://{host}/v1/projects/{proj}/locations/{loc}\
             /publishers/google/models/{model}:predict",
            proj = self.project,
            loc = self.location,
            model = self.model,
        )
    }

    /// Mint (or reuse a cached) short-lived Vertex access token from the
    /// service-account key at `GOOGLE_APPLICATION_CREDENTIALS`.
    async fn access_token(&self) -> Result<String> {
        let provider = self
            .token_provider
            .get_or_try_init(|| async {
                gcp_auth::provider().await.map_err(|e| {
                    anyhow!(
                        "Vertex auth init failed — is GOOGLE_APPLICATION_CREDENTIALS a valid \
                         service-account key? {e}"
                    )
                })
            })
            .await?;
        let token = provider
            .token(&[VERTEX_SCOPE])
            .await
            .map_err(|e| anyhow!("fetching Vertex access token: {e}"))?;
        Ok(token.as_str().to_string())
    }
}

#[async_trait::async_trait]
impl Embedder for VertexClient {
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let token = self.access_token().await?;
        let payload = json!({ "instances": [{ "content": text }] });

        let resp_json = send_json(
            "Vertex",
            self.client
                .post(self.predict_url())
                .bearer_auth(token)
                .json(&payload),
        )
        .await?;
        let values = resp_json["predictions"][0]["embeddings"]["values"].clone();
        if values.is_null() {
            return Err(anyhow!(
                "Vertex embeddings: no values in response (unexpected shape): {}",
                truncate_for_error(&resp_json.to_string())
            ));
        }
        let embedding: Vec<f32> = serde_json::from_value(values)?;
        Ok(embedding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_config(provider: LlmProvider, embed: Option<LlmProvider>) -> LlmConfig {
        LlmConfig {
            provider,
            model: "m".into(),
            embedding_model: "e".into(),
            base_url: None,
            embedding_provider: embed,
            embedding_base_url: None,
            embedding_project: None,
            embedding_location: None,
            request_timeout_secs: 5,
            models_dir: None,
        }
    }

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| map.get(k).cloned()
    }

    /// One-shot HTTP server: captures the raw request, replies with `status`
    /// and `body`. Returns the base URL and a handle yielding the request text.
    async fn one_shot_server(
        status: u16,
        body: String,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read headers, then the declared body.
            loop {
                let n = sock.read(&mut chunk).await.unwrap();
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).to_string();
                if let Some(idx) = text.find("\r\n\r\n") {
                    let len = text
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if buf.len() >= idx + 4 + len {
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            let resp = format!(
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&buf).to_string()
        });
        (format!("http://{addr}"), handle)
    }

    /// DEV-6: a reply where `}` precedes the first `{` used to panic on an
    /// out-of-order slice; now it's simply "no JSON object".
    #[test]
    fn text_after_the_json_is_ignored() {
        let facts = parse_facts(
            "{\"facts\": [{\"fact\": \"Ana paints.\", \"ccl\": \"reality\", \"tags\": [], \"relationships\": []}]}\n\n{\"note\": \"x\"} done",
        )
        .unwrap();
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].fact, "Ana paints.");
        assert!(parse_facts("no json here").is_err());
        let q = parse_questions("{\"questions\": [[\"a?\"]]}\nNote: ok").unwrap();
        assert_eq!(q, vec![vec!["a?"]]);
    }

    #[test]
    fn parse_subjects_skips_bad_entries() {
        let got = parse_subjects(
            r#"{"subjects": [{"name": "Sunrise Bakery", "type": "organization"}, 7, {"name": "Lakeside"}]}"#,
        )
        .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].kind.as_deref(), Some("organization"));
        assert_eq!(got[1].kind, None);
        assert!(parse_subjects(r#"{"other": []}"#).is_err());
    }

    #[test]
    fn parse_concept_reads_a_draft_and_rejects_an_empty_one() {
        let d = parse_concept(
            r#"Here: {"name": "dining out", "description": "Meals out.", "examples": ["cafe receipt"]}"#,
        )
        .unwrap();
        assert_eq!(d.name, "dining out");
        assert_eq!(d.examples, vec!["cafe receipt".to_string()]);
        // Examples are optional; a name and a description are not.
        assert!(parse_concept(r#"{"name": "a", "description": "b"}"#).is_ok());
        assert!(parse_concept(r#"{"name": "", "description": "b"}"#).is_err());
        assert!(parse_concept(r#"{"questions": []}"#).is_err());
    }

    #[test]
    fn parse_questions_is_lenient_per_list() {
        let q = parse_questions(r#"{"questions": [["a?", "b?"], null, ["c?", 3]]}"#).unwrap();
        assert_eq!(q, vec![vec!["a?", "b?"], vec![], vec!["c?"]]);
        assert!(parse_questions(r#"{"facts": []}"#).is_err());
    }

    #[test]
    fn extracted_facts_carry_questions_and_when() {
        let facts = parse_facts(
            r#"{"facts": [
                {"fact": "A", "tags": [], "questions": ["Q?"], "when": "yesterday"},
                {"fact": "B", "tags": [], "questions": null, "when": null},
                {"fact": "C", "tags": []}
            ]}"#,
        )
        .unwrap();
        assert_eq!(facts[0].questions, ["Q?"]);
        assert_eq!(facts[0].when.as_deref(), Some("yesterday"));
        assert!(facts[1].questions.is_empty() && facts[1].when.is_none());
        assert!(facts[2].questions.is_empty());
    }

    #[test]
    fn test_extract_json_object_never_panics() {
        assert_eq!(extract_json_object("} sorry {"), None);
        assert_eq!(extract_json_object("no braces"), None);
        assert_eq!(extract_json_object("}"), None);
        assert_eq!(
            extract_json_object("Sure! {\"facts\": []} hope that helps"),
            Some("{\"facts\": []}")
        );
    }

    /// QA-10 / DEV-13: a missing key never becomes `dummy_key`. A missing
    /// embedding key gives a stub embedder that fails with an actionable
    /// message; a missing chat key gives no chat model. Both warn at startup.
    #[tokio::test]
    async fn test_missing_key_yields_not_configured_error() {
        let setup = create_models(&test_config(LlmProvider::Openai, None), &env(&[]));
        assert!(
            setup
                .warnings
                .iter()
                .any(|w| w.contains("LLM not configured") && w.contains("OPENAI_API_KEY"))
        );
        let err = setup
            .models
            .embedder
            .embed_text("hi")
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("LLM not configured: set OPENAI_API_KEY"),
            "{err}"
        );
        assert!(!err.contains("dummy"));
        assert!(setup.models.chat.is_none(), "no key, no chat model");
    }

    /// 3.7b: Anthropic can't be built as an embedder (it has no embeddings
    /// API). Config validation rejects it at startup; the factory refuses
    /// too, instead of returning a client that fails on the first embed.
    #[tokio::test]
    async fn test_anthropic_is_never_an_embedder() {
        let cfg = test_config(LlmProvider::Anthropic, None);
        let setup = create_models(&cfg, &env(&[("ANTHROPIC_API_KEY", "k")]));
        assert!(setup.models.chat.is_some(), "anthropic chats");
        assert!(
            setup
                .warnings
                .iter()
                .any(|w| w.contains("embedder unavailable") && w.contains("anthropic")),
            "{:?}",
            setup.warnings
        );
        let err = setup.models.embedder.embed_text("x").await.unwrap_err();
        assert!(err.to_string().contains("no embeddings API"), "{err}");
    }

    /// The chat LLM is optional: `provider = none` gives no chat model (the
    /// no-chat mode) while embeddings still come from the configured embedder.
    #[tokio::test]
    async fn test_no_chat_provider_is_store_and_search_mode() {
        let cfg = test_config(LlmProvider::None, Some(LlmProvider::Custom));
        let setup = create_models(&cfg, &env(&[]));
        assert!(setup.models.chat.is_none());
        assert!(
            setup
                .warnings
                .iter()
                .any(|w| w.contains(LLM_NOT_CONFIGURED)),
            "{:?}",
            setup.warnings
        );
        assert_eq!(setup.models.embedder.embedding_model_id(), "custom:e");
    }

    #[test]
    fn test_chat_provider_gives_a_chat_model() {
        let cfg = test_config(LlmProvider::Custom, None);
        let setup = create_models(&cfg, &env(&[]));
        assert!(setup.models.chat.is_some());
    }

    #[test]
    fn test_embedding_none_is_an_unusable_embedder() {
        let cfg = test_config(LlmProvider::None, Some(LlmProvider::None));
        let setup = create_models(&cfg, &env(&[]));
        assert!(
            setup
                .warnings
                .iter()
                .any(|w| w.contains("embedder unavailable")),
            "{:?}",
            setup.warnings
        );
    }

    #[cfg(feature = "local-embeddings")]
    fn local_config(models_dir: Option<std::path::PathBuf>) -> LlmConfig {
        let mut cfg = test_config(LlmProvider::None, Some(LlmProvider::Local));
        cfg.embedding_model = "BGE-small-en-v1.5".into();
        cfg.models_dir = models_dir;
        cfg
    }

    /// The local embedder reports its dimension and canonical id without any
    /// I/O (no model download in the default test run).
    #[cfg(feature = "local-embeddings")]
    #[tokio::test]
    async fn test_local_embedder_dim_and_id_without_io() {
        let dir = std::env::temp_dir().join("neurolithe-llm-test-never-created");
        let setup = create_models(&local_config(Some(dir.clone())), &env(&[]));
        assert_eq!(setup.models.embedder.embedding_dim().await.unwrap(), 384);
        assert_eq!(
            setup.models.embedder.embedding_model_id(),
            "local:bge-small-en-v1.5"
        );
        assert_eq!(
            embedding_model_id(&local_config(None)),
            "local:bge-small-en-v1.5"
        );
        assert!(!dir.exists(), "dim/id must not create the model cache");
    }

    /// Without a models dir the local embedder refuses (never the CWD).
    #[cfg(feature = "local-embeddings")]
    #[tokio::test]
    async fn test_local_embedder_requires_models_dir() {
        let setup = create_models(&local_config(None), &env(&[]));
        let err = setup
            .models
            .embedder
            .embed_text("x")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("model cache dir not set"), "{err}");
    }

    #[cfg(feature = "local-embeddings")]
    #[test]
    fn test_unknown_local_model_is_reported_at_startup() {
        let mut cfg = local_config(Some(std::env::temp_dir()));
        cfg.embedding_model = "text-embedding-3-small".into();
        let setup = create_models(&cfg, &env(&[]));
        assert!(
            setup
                .warnings
                .iter()
                .any(|w| w.contains("unknown local embedding model")),
            "{:?}",
            setup.warnings
        );
    }

    /// SEC-09: `custom` must never read `OPENAI_API_KEY` (it may point at any
    /// host); only `NEUROLITHE_API_KEY`, and it is optional (keyless Ollama).
    #[test]
    fn test_custom_provider_never_reads_openai_key() {
        let lookup = env(&[("OPENAI_API_KEY", "sk-real-openai")]);
        assert_eq!(resolve_api_key(&LlmProvider::Custom, &lookup), None);
        let lookup = env(&[
            ("OPENAI_API_KEY", "sk-real-openai"),
            ("NEUROLITHE_API_KEY", "nl-key"),
        ]);
        assert_eq!(
            resolve_api_key(&LlmProvider::Custom, &lookup).as_deref(),
            Some("nl-key")
        );
        // Keyless custom is a valid setup: no warning, no stub.
        let setup = create_models(
            &test_config(LlmProvider::Custom, None),
            &env(&[("OPENAI_API_KEY", "sk-real-openai")]),
        );
        assert!(setup.warnings.is_empty(), "{:?}", setup.warnings);
    }

    /// SEC-09: the keyless custom client sends no Authorization header at all,
    /// even when OPENAI_API_KEY is present in the environment.
    #[tokio::test]
    async fn test_custom_request_carries_no_openai_key() {
        let (url, server) =
            one_shot_server(200, r#"{"data":[{"embedding":[0.5,0.25]}]}"#.into()).await;
        let mut cfg = test_config(LlmProvider::Custom, None);
        cfg.base_url = Some(url);
        let setup = create_models(&cfg, &env(&[("OPENAI_API_KEY", "sk-real-openai")]));
        let v = setup.models.embedder.embed_text("hello").await.unwrap();
        assert_eq!(v, vec![0.5, 0.25]);
        let request = server.await.unwrap().to_ascii_lowercase();
        assert!(!request.contains("sk-real-openai"));
        assert!(!request.contains("authorization:"), "{request}");
    }

    /// DEV-14 / SEC-08: the Gemini key goes in the `x-goog-api-key` header,
    /// never the URL; and an upstream error body is truncated (SEC-09).
    #[tokio::test]
    async fn test_gemini_key_in_header_and_error_body_truncated() {
        let huge = format!("{{\"error\":\"{}\"}}", "x".repeat(5000));
        let (url, server) = one_shot_server(500, huge).await;
        let mut client = GeminiClient::new(
            build_http_client(Duration::from_secs(5)),
            "SECRET-GEMINI-KEY".into(),
            "chat".into(),
            "emb".into(),
        );
        client.base_url = url;

        let err = client.embed_text("hi").await.unwrap_err().to_string();
        let request = server.await.unwrap();
        let request_line = request.lines().next().unwrap_or("");
        assert!(
            !request_line.contains("SECRET-GEMINI-KEY"),
            "key leaked into URL: {request_line}"
        );
        assert!(!request_line.contains("key="));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("x-goog-api-key: secret-gemini-key")
        );
        assert!(err.contains("500"), "{err}");
        assert!(
            err.len() < 500,
            "error body not truncated ({} chars)",
            err.len()
        );
        assert!(!err.contains("SECRET-GEMINI-KEY"));
    }

    /// SEC-08: transport errors don't echo the request URL (which can carry
    /// credentials or internal hosts) back to the caller.
    #[tokio::test]
    async fn test_transport_error_strips_url() {
        // Bind then drop, so the port refuses connections.
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let client = OpenAiClient::new(
            build_http_client(Duration::from_secs(5)),
            None,
            "m".into(),
            "e".into(),
            Some(format!("http://127.0.0.1:{port}/v1?token=SECRET-IN-URL")),
        );
        let err = client.embed_text("hi").await.unwrap_err().to_string();
        assert!(!err.contains("SECRET-IN-URL"), "{err}");
        assert!(!err.contains("127.0.0.1"), "{err}");
    }

    /// DEV-5: a provider that accepts the connection but never answers must
    /// time out instead of hanging the caller forever.
    #[tokio::test]
    async fn test_hung_provider_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _hold = tokio::spawn(async move {
            let (_sock, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        let client = OpenAiClient::new(
            build_http_client(Duration::from_millis(300)),
            None,
            "m".into(),
            "e".into(),
            Some(format!("http://{addr}")),
        );
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(Duration::from_secs(5), client.embed_text("hi"))
            .await
            .expect("request must time out on its own")
            .unwrap_err()
            .to_string();
        assert!(started.elapsed() < Duration::from_secs(3));
        assert!(err.contains("timed out"), "{err}");
    }

    #[test]
    fn test_plaintext_remote_detection() {
        assert!(is_plaintext_remote("http://openrouter.example/api"));
        assert!(!is_plaintext_remote("http://localhost:11434/v1"));
        assert!(!is_plaintext_remote("http://127.0.0.1:11434/v1"));
        assert!(!is_plaintext_remote("https://api.openai.com/v1"));
    }

    /// REV-7: IPv6 loopback, the whole 127/8 block and `localhost` in any case
    /// are local; an uppercase scheme is still plain HTTP.
    #[test]
    fn test_plaintext_remote_parses_urls() {
        assert!(!is_plaintext_remote("http://[::1]:11434/v1"));
        assert!(!is_plaintext_remote("http://127.0.0.2:11434/v1"));
        assert!(!is_plaintext_remote("http://LOCALHOST:11434"));
        assert!(is_plaintext_remote("HTTP://openrouter.example/api"));
        assert!(is_plaintext_remote("http://[2001:db8::1]/v1"));
        assert!(is_plaintext_remote("http://10.0.0.5:8080/v1"));
    }

    /// REV-7: anthropic/gemini ignore `base_url`, so an http base URL must not
    /// trigger a warning for their key; openai with the same URL must.
    #[test]
    fn test_plaintext_warning_only_for_providers_using_base_url() {
        let keys = env(&[
            ("ANTHROPIC_API_KEY", "a"),
            ("OPENAI_API_KEY", "o"),
            ("GEMINI_API_KEY", "g"),
        ]);
        let mut cfg = test_config(LlmProvider::Anthropic, Some(LlmProvider::Gemini));
        cfg.base_url = Some("http://10.0.0.5:8080/v1".into());
        let setup = create_models(&cfg, &keys);
        assert!(
            !setup.warnings.iter().any(|w| w.contains("plain HTTP")),
            "{:?}",
            setup.warnings
        );

        let mut cfg = test_config(LlmProvider::Openai, None);
        cfg.base_url = Some("http://10.0.0.5:8080/v1".into());
        let setup = create_models(&cfg, &keys);
        assert!(
            setup.warnings.iter().any(|w| w.contains("plain HTTP")),
            "{:?}",
            setup.warnings
        );
    }

    /// With questions off, the prompt neither asks for them nor shows the
    /// field; either way it carries the participant, entity and relation
    /// rules.
    #[test]
    fn extraction_prompt_follows_the_options() {
        use crate::domain::ports::ExtractionOptions;
        let on = extraction_prompt(&[], &ExtractionOptions { questions: true });
        let off = extraction_prompt(&[], &ExtractionOptions { questions: false });
        assert!(on.contains("Questions: for each fact") && on.contains("\"questions\": ["));
        assert!(!off.contains("Questions:") && !off.contains("\"questions\""));
        for p in [&on, &off] {
            assert!(p.contains("Who took part"));
            assert!(p.contains("The person being told is not a participant"));
            assert!(p.contains("use its name exactly as listed"));
            assert!(p.contains("about, did, attended, visited, made, owns"));
            assert!(p.contains("description of a photo"));
        }
    }
}
