//! Document subjects: the people, organizations, places and things a
//! document is about, so documents about the same subject meet at one node
//! of the fact graph (ROADMAP item 4).
//!
//! A chat model names them from the document's title and summary, once per
//! new or changed document (see `application::ingestion`), and
//! `neurolithe link-subjects` does the same for documents stored before.
//! The rules here clean what the model returns: blank, over-long and
//! duplicate names are dropped, types map to the graph's entity types, and
//! at most [`MAX_SUBJECTS`] are kept. Search reads the links through the
//! graph leg and never calls a model.

use crate::domain::graph::{entity_key, entity_type, is_entity_name};
use serde::Deserialize;
use std::collections::HashSet;

/// Most subjects one document links to.
pub const MAX_SUBJECTS: usize = 10;

/// Most characters of a summary sent to the model.
pub const INPUT_MAX_CHARS: usize = 6000;

/// Payload key holding the names a document fact was linked to. Its
/// presence (even as an empty list) marks the document as done, so the
/// backfill does not ask again.
pub const SUBJECTS_KEY: &str = "subjects";

/// One subject as the model wrote it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SubjectDraft {
    #[serde(default)]
    pub name: String,
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
}

/// A subject to link: its name and one of `domain::graph::ENTITY_TYPES`.
#[derive(Debug, Clone, PartialEq)]
pub struct Subject {
    pub name: String,
    pub entity_type: &'static str,
}

/// The model's input: the title line (when given and not already the
/// summary's first line), then the summary, cut to [`INPUT_MAX_CHARS`].
pub fn subjects_input(title: Option<&str>, summary: &str) -> String {
    let summary = summary.trim();
    let head: String = summary.chars().take(INPUT_MAX_CHARS).collect();
    match title.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) if !summary.starts_with(t) => format!("Title: {t}\n\n{head}"),
        _ => head,
    }
}

/// The subjects to link from the model's drafts: names trimmed of
/// surrounding punctuation, entity names only (`graph::is_entity_name`),
/// one per entity key, no topics (tags already link those), at most
/// [`MAX_SUBJECTS`], in the model's order.
pub fn select(drafts: &[SubjectDraft]) -> Vec<Subject> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for d in drafts {
        let name = d
            .name
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | '*' | '.' | ',' | ':' | ';'))
            .trim();
        if name.is_empty() || !is_entity_name(name) || !name.chars().any(char::is_alphabetic) {
            continue;
        }
        let kind = entity_type(d.kind.as_deref());
        if kind == "topic" {
            continue;
        }
        let Some(key) = entity_key(name) else {
            continue;
        };
        if !seen.insert(key) {
            continue;
        }
        out.push(Subject {
            name: name.to_string(),
            entity_type: kind,
        });
        if out.len() == MAX_SUBJECTS {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(name: &str, kind: &str) -> SubjectDraft {
        SubjectDraft {
            name: name.into(),
            kind: Some(kind.into()),
        }
    }

    #[test]
    fn select_cleans_maps_and_dedupes() {
        let out = select(&[
            draft("  Sunrise Bakery ", "company"),
            draft("Ana Ruiz", "person"),
            draft("ana ruiz", "person"),
            draft("Lakeside", "city"),
            draft("", "person"),
            draft("1234", "thing"),
            draft("baking", "topic"),
            draft("**Harbor Dental**", "org"),
        ]);
        let got: Vec<_> = out
            .iter()
            .map(|s| (s.name.as_str(), s.entity_type))
            .collect();
        assert_eq!(
            got,
            vec![
                ("Sunrise Bakery", "organization"),
                ("Ana Ruiz", "person"),
                ("Lakeside", "place"),
                ("Harbor Dental", "organization"),
            ]
        );
    }

    #[test]
    fn select_drops_long_phrases_and_caps_the_count() {
        let long = draft("a receipt for two loaves of bread and a cake", "thing");
        assert!(select(&[long]).is_empty());
        let many: Vec<_> = (0..20)
            .map(|i| {
                draft(
                    &format!("Shop {}", (b'A' + i as u8) as char),
                    "organization",
                )
            })
            .collect();
        assert_eq!(select(&many).len(), MAX_SUBJECTS);
    }

    #[test]
    fn input_adds_a_title_unless_the_summary_starts_with_it() {
        assert_eq!(
            subjects_input(Some("Invoice"), "Body"),
            "Title: Invoice\n\nBody"
        );
        assert_eq!(
            subjects_input(Some("Invoice"), "Invoice — Body"),
            "Invoice — Body"
        );
        assert_eq!(subjects_input(None, "  Body "), "Body");
        let long = "x".repeat(INPUT_MAX_CHARS + 5);
        assert_eq!(subjects_input(None, &long).len(), INPUT_MAX_CHARS);
    }
}
