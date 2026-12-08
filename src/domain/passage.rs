//! The passage of a document that answers a query: the window of at most
//! `max_chars` characters holding the most distinct query words.
//!
//! Recall finds a document by its whole meaning, but the caller needs the few
//! lines that matter, not a summary of the whole thing. Choosing the window in
//! Rust from the stored full text needs no extra index and no re-ingest; its
//! cost is a linear scan of one document per hit.

use crate::domain::ranking::{content_terms, stem};
use std::collections::{HashMap, HashSet};

/// Marks text cut from either side of a passage.
const ELLIPSIS: &str = "…";

/// A word of the body: its byte span and its stemmed form when it is a
/// query word.
struct Word<'q> {
    start: usize,
    end: usize,
    term: Option<&'q str>,
}

/// The best passage of `body` for `query`, at most about `max_chars`
/// characters (plus ellipses where it was cut). The whole body when it fits;
/// its opening when no query word occurs in it; `None` for an empty body.
/// Ties go to the earliest window.
pub fn best_passage(body: &str, query: &str, max_chars: usize) -> Option<String> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    if body.chars().count() <= max_chars {
        return Some(body.to_string());
    }
    let wanted: HashSet<String> = content_terms(query).into_iter().collect();
    let words = words(body, &wanted);
    if words.is_empty() {
        return Some(cut(body, 0, body.len()));
    }

    // Two pointers over words: the window [i, j) spans at most max_chars.
    let char_at = char_offsets(body);
    let span = |i: usize, j: usize| char_at[&words[j].end] - char_at[&words[i].start];
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let (mut best, mut best_score) = ((0, 0), (0usize, 0usize));
    let mut j = 0;
    let mut hits = 0;
    for i in 0..words.len() {
        while j < words.len() && span(i, j) <= max_chars {
            if let Some(t) = words[j].term {
                *counts.entry(t).or_default() += 1;
                hits += 1;
            }
            j += 1;
        }
        let score = (counts.len(), hits);
        if j > i && score > best_score {
            best_score = score;
            best = (i, j);
        }
        if j == i {
            // A single word longer than the window: skip it.
            j += 1;
            continue;
        }
        if let Some(t) = words[i].term {
            hits -= 1;
            let c = counts.get_mut(t).expect("counted");
            *c -= 1;
            if *c == 0 {
                counts.remove(t);
            }
        }
    }
    if best_score.0 == 0 {
        // No query word anywhere: the opening is the best guess.
        let (mut end, mut k) = (words[0].end, 0);
        while k < words.len() && span(0, k) <= max_chars {
            end = words[k].end;
            k += 1;
        }
        return Some(cut(body, 0, end));
    }
    let (i, j) = best;
    Some(cut(body, words[i].start, words[j - 1].end))
}

/// The alphanumeric words of `text`, each tagged with its stem when that is
/// in `wanted`.
fn words<'q>(text: &str, wanted: &'q HashSet<String>) -> Vec<Word<'q>> {
    let mut out = Vec::new();
    let mut start = None;
    let mut push = |s: usize, e: usize| {
        let term = wanted.get(&stem(&text[s..e])).map(String::as_str);
        out.push(Word {
            start: s,
            end: e,
            term,
        });
    };
    for (pos, c) in text.char_indices() {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(pos),
            (false, Some(s)) => {
                push(s, pos);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        push(s, text.len());
    }
    out
}

/// Character index of every char boundary (byte offset) of `text`.
fn char_offsets(text: &str) -> HashMap<usize, usize> {
    let mut map: HashMap<usize, usize> = text
        .char_indices()
        .enumerate()
        .map(|(n, (b, _))| (b, n))
        .collect();
    map.insert(text.len(), text.chars().count());
    map
}

/// `text[start..end]`, with an ellipsis on each side that was cut.
fn cut(text: &str, start: usize, end: usize) -> String {
    let mut out = String::new();
    if start > 0 {
        out.push_str(ELLIPSIS);
    }
    out.push_str(text[start..end].trim());
    if end < text.len() {
        out.push_str(ELLIPSIS);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filler(n: usize) -> String {
        "lorem ipsum dolor sit amet ".repeat(n)
    }

    #[test]
    fn short_bodies_come_back_whole() {
        assert_eq!(
            best_passage("  A short note. ", "note", 100).unwrap(),
            "A short note."
        );
        assert_eq!(best_passage("   ", "note", 100), None);
    }

    #[test]
    fn the_window_with_the_most_query_words_wins() {
        let body = format!(
            "{}The plumber fixed the kitchen sink on Tuesday. {}",
            filler(20),
            filler(20)
        );
        let p = best_passage(&body, "when was the kitchen sink fixed?", 60).unwrap();
        assert!(p.contains("kitchen sink"), "{p}");
        assert!(p.contains("fixed"), "{p}");
        assert!(p.starts_with(ELLIPSIS) && p.ends_with(ELLIPSIS), "{p}");
        assert!(p.chars().count() <= 60 + 2, "{p}");
    }

    #[test]
    fn distinct_words_beat_repeats() {
        let body = format!(
            "sink sink sink sink. {} invoice paid for the sink repair. {}",
            filler(10),
            filler(10)
        );
        let p = best_passage(&body, "sink invoice paid", 40).unwrap();
        assert!(p.contains("invoice"), "{p}");
    }

    #[test]
    fn stems_match() {
        let body = format!("{}She painted two portraits. {}", filler(10), filler(10));
        let p = best_passage(&body, "painting portrait", 40).unwrap();
        assert!(p.contains("painted two portraits"), "{p}");
    }

    #[test]
    fn no_match_returns_the_opening() {
        let body = format!("Opening line here. {}", filler(20));
        let p = best_passage(&body, "zebra", 30).unwrap();
        assert!(p.starts_with("Opening line"), "{p}");
        assert!(p.ends_with(ELLIPSIS));
    }

    #[test]
    fn multibyte_text_is_cut_on_char_boundaries() {
        let body = format!(
            "{}Café crème brûlée à Montréal. {}",
            "é ".repeat(50),
            "ü ".repeat(50)
        );
        let p = best_passage(&body, "brûlée Montréal", 30).unwrap();
        assert!(p.contains("brûlée"), "{p}");
    }
}
