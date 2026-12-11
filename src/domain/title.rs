//! Title matches (ROADMAP item 5): a document whose **title** carries the
//! query's words is more likely the document the query means than one that
//! only mentions them somewhere in its text. Search ranks such documents in
//! a third list (the title leg) and fuses it with the vector and keyword
//! legs by reciprocal rank, at `[retrieval] title_weight`.
//!
//! A title is a document's name: an LTM leaf's tree-node name, or the first
//! line of an STM document fact (its summary's heading). Dialogue facts
//! have no title, so they are never in this list. Words are compared as
//! [`content_terms`] (stop-words dropped, light stemming), so "Invoices"
//! matches "invoice" and "repairs" matches "Repair".

use super::ranking::content_terms;
use std::collections::HashSet;

/// The title of an STM document fact: the first non-empty line of its text,
/// or `None` when that line carries no words.
pub fn first_line(text: &str) -> Option<&str> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    line.chars().any(char::is_alphanumeric).then_some(line)
}

/// How well `title` matches the query terms: the share of the distinct
/// `query_terms` that appear among the title's words (0 when none do).
pub fn title_match(title: &str, query_terms: &[String]) -> f64 {
    let wanted: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
    if wanted.is_empty() {
        return 0.0;
    }
    let words: HashSet<String> = content_terms(title).into_iter().collect();
    let found = wanted.iter().filter(|t| words.contains(**t)).count();
    found as f64 / wanted.len() as f64
}

/// The title leg: of `candidates` (`(key, title)`, in their existing best
/// first order), those whose title matches `query`, best first: more of the
/// query's words first, then the shorter title (fewer other words, so more
/// about just this), then the existing order. Candidates whose title matches
/// none of the words are left out; so is everything when the query has no
/// content words.
pub fn title_leg<K: Clone>(candidates: &[(K, String)], query: &str) -> Vec<K> {
    let terms = content_terms(query);
    if terms.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(usize, f64, usize, &K)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, (key, title))| {
            let m = title_match(title, &terms);
            (m > 0.0).then(|| (i, m, content_terms(title).len(), key))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    scored.into_iter().map(|(_, _, _, k)| k.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cands(titles: &[&str]) -> Vec<(usize, String)> {
        titles
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.to_string()))
            .collect()
    }

    #[test]
    fn first_line_is_the_heading() {
        assert_eq!(
            first_line("\n  **Lease Agreement — Maple St**\n\nThe tenant…"),
            Some("**Lease Agreement — Maple St**")
        );
        assert_eq!(first_line("---\nbody"), None);
        assert_eq!(first_line("   "), None);
    }

    #[test]
    fn matching_ignores_case_markup_and_inflection() {
        let terms = content_terms("bakery invoices");
        assert_eq!(title_match("**Invoice — Sunrise Bakery**", &terms), 1.0);
        assert_eq!(title_match("Bakery opening hours", &terms), 0.5);
        assert_eq!(title_match("Gym membership", &terms), 0.0);
        assert_eq!(title_match("anything", &[]), 0.0);
    }

    #[test]
    fn the_leg_puts_full_short_title_matches_first() {
        let c = cands(&[
            "Weekly notes mentioning a bakery invoice and more",
            "Gym membership",
            "Bakery opening hours",
            "Invoice — Sunrise Bakery",
        ]);
        // Both words beat one; of two full matches, the shorter title wins;
        // a title with none of the words is left out.
        assert_eq!(title_leg(&c, "the bakery invoice"), vec![3, 0, 2]);
    }

    #[test]
    fn equal_titles_keep_their_order_and_empty_queries_rank_nothing() {
        let c = cands(&["Order Summary", "Order Summary"]);
        assert_eq!(title_leg(&c, "order"), vec![0, 1]);
        assert!(title_leg(&c, "the of and").is_empty());
        assert!(title_leg(&c, "").is_empty());
    }
}
