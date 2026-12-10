//! Category-word questions: "What hobbies does Ana have?", "Which places has
//! the family visited?".
//!
//! Such a question names a category, and the facts that answer it name its
//! instances ("Ana took up pottery", "Ana goes birdwatching") and never the
//! category word. The query's own vector is dominated by the person it names,
//! so every fact about that person ranks alike, and the facts that answer it
//! sit among them in no particular order. The category leg of search
//! (`infrastructure::repository::search`) ranks the facts linked to the
//! people and groups the question names by closeness to the category word
//! alone, which separates "kayaking" from "dentist appointment" well.
//!
//! This module only finds the category word; it needs no model. The leg then
//! costs one embedding of that word (cached by the caller).

/// Words that open a question with a category: "what <category> …",
/// "which <category> …".
const OPENERS: &[&str] = &["what", "which"];

/// Words after the opener that wrap the category ("what kinds of sports").
const WRAPPERS: &[&str] = &["kind", "kinds", "type", "types", "sort", "sorts"];

/// Auxiliary verbs that must follow the category word: in "what sports has
/// Lena done", "has" marks "sports" as the noun the question is about. A
/// question whose second word is already one of these ("what does Lia
/// like?") has no category word.
const AUXILIARIES: &[&str] = &[
    "is", "are", "was", "were", "has", "have", "had", "does", "do", "did", "can", "could", "will",
    "would", "should", "might",
];

/// Words that never are a category, though they can stand in its place
/// ("what else has …", "which one is …").
const NOT_CATEGORIES: &[&str] = &[
    "else", "one", "ones", "time", "day", "year", "kind", "kinds", "type", "types", "sort",
    "sorts", "of", "the", "a", "an", "about",
];

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

/// The category word a question asks about, lower-cased, if it has one:
/// `what|which [kind(s)|type(s)|sort(s) of] <word> <auxiliary> …`, or
/// `what are|were <name>'s <word>?` at the end of the question. `None` for
/// any other query, so ordinary searches are untouched.
pub fn category_word(query: &str) -> Option<String> {
    let w = words(query);
    let opener = w.first()?;
    if !OPENERS.contains(&opener.as_str()) {
        return None;
    }
    let mut i = 1;
    if w.get(i).is_some_and(|x| WRAPPERS.contains(&x.as_str())) && w.get(i + 1)? == "of" {
        i += 2;
    }
    let candidate = w.get(i)?;
    let next = w.get(i + 1)?;
    if AUXILIARIES.contains(&next.as_str()) && is_category(candidate) {
        return Some(candidate.clone());
    }
    // "What are Ana's hobbies?": the category closes the question, after a
    // possessive.
    if i == 1 && matches!(candidate.as_str(), "are" | "were") && w.len() >= 4 {
        let last = w.last()?;
        let before = &w[w.len() - 2];
        if before.ends_with("'s") && is_category(last) {
            return Some(last.clone());
        }
    }
    None
}

fn is_category(word: &str) -> bool {
    word.len() >= 3
        && word.chars().all(|c| c.is_alphabetic() || c == '-')
        && !AUXILIARIES.contains(&word)
        && !NOT_CATEGORIES.contains(&word)
        && !OPENERS.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cw(q: &str) -> Option<String> {
        category_word(q)
    }

    #[test]
    fn finds_the_category_before_an_auxiliary() {
        assert_eq!(
            cw("What hobbies does Ana have?").as_deref(),
            Some("hobbies")
        );
        assert_eq!(
            cw("Which places has Lena's family visited this year?").as_deref(),
            Some("places")
        );
        assert_eq!(
            cw("What sports has Lena's family done together?").as_deref(),
            Some("sports")
        );
        assert_eq!(
            cw("What instrument is Dana learning?").as_deref(),
            Some("instrument")
        );
    }

    #[test]
    fn reads_through_kind_of() {
        assert_eq!(
            cw("What kinds of books does Theo read?").as_deref(),
            Some("books")
        );
        assert_eq!(cw("what type of pet did Kim adopt").as_deref(), Some("pet"));
    }

    #[test]
    fn finds_a_closing_category_after_a_possessive() {
        assert_eq!(cw("What are Ana's hobbies?").as_deref(), Some("hobbies"));
        assert_eq!(cw("What were Raj's injuries?").as_deref(), Some("injuries"));
    }

    #[test]
    fn leaves_other_questions_alone() {
        for q in [
            "What does Lia like?",
            "What is Noah allergic to?",
            "What happened with Kim's kitten?",
            "Who is Leo?",
            "Where does Dana live now?",
            "Tell me about Dana's cat.",
            "What else has Ana done?",
            "Which one is Theo's?",
            "When is the Harbour Half Marathon?",
            "What",
            "",
            "What are the plans?",
        ] {
            assert_eq!(cw(q), None, "{q}");
        }
    }
}
