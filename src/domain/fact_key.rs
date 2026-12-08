//! What a fact is found by.
//!
//! A fact's sentence alone is a poor search key: a question asked in other
//! words, or about the question a reply answered ("Any fun plans for the
//! summer?" → "Caroline is researching adoption agencies."), ranks it low.
//! So each fact may carry a few short questions it answers, written by the
//! extractor (or the caller of `store_memory`). They are stored in the
//! payload under [`QUESTIONS_KEY`], indexed by the keyword leg (their own
//! column of `fts_nodes`) and embedded with the fact by the vector leg
//! ([`search_text`]). Recall still returns the fact text only.
//!
//! The date annotation code adds to a fact with a time expression (`…
//! ("two weekends ago", said 2023-07-17 = 2023-07-08 to 2023-07-09).`, see
//! `domain::when`) is returned with the fact but not embedded: dates and
//! the word "said" would pull the vector towards every other dated fact and
//! away from what the fact is about ([`plain_fact`]).

use serde_json::Value;

/// Payload key of a fact's questions (an array of strings).
pub const QUESTIONS_KEY: &str = "questions";
/// At most this many questions are kept from one extraction or call.
pub const MAX_QUESTIONS: usize = 4;
/// A fact reinforced by later turns keeps at most this many questions.
pub const MAX_MERGED_QUESTIONS: usize = 8;
/// Longer questions are cut to this many characters.
pub const MAX_QUESTION_CHARS: usize = 200;

/// `raw` trimmed, cut to [`MAX_QUESTION_CHARS`], without blanks and
/// duplicates (case-insensitive), at most [`MAX_QUESTIONS`].
pub fn clean_questions<I, S>(raw: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out: Vec<String> = Vec::new();
    for q in raw {
        let q: String = q.as_ref().trim().chars().take(MAX_QUESTION_CHARS).collect();
        let q = q.trim().to_string();
        if q.is_empty() || out.iter().any(|o| o.eq_ignore_ascii_case(&q)) {
            continue;
        }
        out.push(q);
        if out.len() == MAX_QUESTIONS {
            break;
        }
    }
    out
}

/// The questions stored in a node payload (none for older facts).
pub fn questions_of(payload: &Value) -> Vec<String> {
    payload
        .get(QUESTIONS_KEY)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// `a` followed by the questions of `b` it lacks, at most
/// [`MAX_MERGED_QUESTIONS`].
pub fn union_questions(a: &[String], b: &[String]) -> Vec<String> {
    let mut out = a.to_vec();
    for q in b {
        if out.len() >= MAX_MERGED_QUESTIONS {
            break;
        }
        if !out.iter().any(|o| o.eq_ignore_ascii_case(q)) {
            out.push(q.clone());
        }
    }
    out.truncate(MAX_MERGED_QUESTIONS);
    out
}

/// The text a fact is embedded by: the fact, then the questions it answers.
/// Just the fact when it has none, so facts stored before questions existed
/// keep the vectors they have.
pub fn search_text(fact: &str, questions: &[String]) -> String {
    if questions.is_empty() {
        return fact.to_string();
    }
    format!("{fact} (Answers: {})", questions.join(" "))
}

/// A payload's fact without the date annotation `domain::when` appended
/// (the payload's `when.phrase` says where it starts); the fact as stored
/// when it has none.
pub fn plain_fact(payload: &Value) -> String {
    let fact = payload.get("fact").and_then(Value::as_str).unwrap_or("");
    let phrase = payload
        .get("when")
        .and_then(|w| w.get("phrase"))
        .and_then(Value::as_str);
    match phrase.and_then(|p| fact.rfind(&format!(" (\"{p}\", said "))) {
        Some(cut) => format!("{}.", fact[..cut].trim_end_matches('.')),
        None => fact.to_string(),
    }
}

/// [`search_text`] of a node payload, without its date annotation.
pub fn payload_search_text(payload: &Value) -> String {
    search_text(&plain_fact(payload), &questions_of(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn questions_are_cleaned_and_capped() {
        let long = "x".repeat(500);
        let q = clean_questions([
            "  What are Ana's summer plans? ",
            "",
            "what are ana's summer plans?",
            long.as_str(),
            "a",
            "b",
            "c",
        ]);
        assert_eq!(q.len(), MAX_QUESTIONS);
        assert_eq!(q[0], "What are Ana's summer plans?");
        assert_eq!(q[1].chars().count(), MAX_QUESTION_CHARS);
        assert_eq!(q[2..], ["a", "b"]);
    }

    #[test]
    fn search_text_appends_questions() {
        assert_eq!(search_text("Ana paints.", &[]), "Ana paints.");
        assert_eq!(
            search_text(
                "Ana paints.",
                &["What does Ana do?".into(), "Hobbies?".into()]
            ),
            "Ana paints. (Answers: What does Ana do? Hobbies?)"
        );
        let payload = json!({"fact": "Ana paints.", "questions": ["What does Ana do?"]});
        assert_eq!(
            payload_search_text(&payload),
            "Ana paints. (Answers: What does Ana do?)"
        );
        assert_eq!(
            payload_search_text(&json!({"fact": "Old fact"})),
            "Old fact"
        );
    }

    #[test]
    fn the_date_annotation_is_not_embedded() {
        let payload = json!({
            "fact": "Ana went hiking two weekends ago (\"two weekends ago\", said 2023-07-17 = 2023-07-08 to 2023-07-09).",
            "when": {"phrase": "two weekends ago", "said": "2023-07-17"},
            "questions": ["Where did Ana hike?"]
        });
        assert_eq!(plain_fact(&payload), "Ana went hiking two weekends ago.");
        assert_eq!(
            payload_search_text(&payload),
            "Ana went hiking two weekends ago. (Answers: Where did Ana hike?)"
        );
        // No `when`: the text is the key, brackets and all.
        let plain = json!({"fact": "Ana (a painter) paints."});
        assert_eq!(plain_fact(&plain), "Ana (a painter) paints.");
    }

    #[test]
    fn union_keeps_order_and_cap() {
        let a: Vec<String> = (0..6).map(|i| format!("q{i}")).collect();
        let b: Vec<String> = vec!["Q1".into(), "new1".into(), "new2".into(), "new3".into()];
        let u = union_questions(&a, &b);
        assert_eq!(u.len(), MAX_MERGED_QUESTIONS);
        assert_eq!(u[6..], ["new1", "new2"]);
    }
}
