//! The fact graph: what links facts to each other.
//!
//! A fact is the centre of its own small star: it links to the entities it
//! mentions (people, places, organizations, events, activities, topics,
//! things) and to the time period it is about. Two facts about the same
//! thing share a node, so recall can reach a fact through what the query is
//! about even when the fact's own words rank it low (the graph leg of
//! search, see `infrastructure::repository::graph_leg`).
//!
//! The rules here decide when two names are the same node, which node a
//! date range links to, and how much a shared node counts:
//!
//! - [`entity_key`]: names that mean the same thing get the same key
//!   (case, articles, possessives, plurals, a few family synonyms), so they
//!   resolve to one node. Matching is by key only, never by vector distance:
//!   the facts' distance thresholds would merge "Ana's kids" into "Ana".
//! - [`period_keys`]: a date range links to its months (or years, for a long
//!   range); [`query_period_patterns`] finds the periods a query mentions.
//! - [`node_weight`]: a node linked to a large share of all facts (a
//!   speaker, "family") counts little, a node linked to a few counts a lot.

use crate::domain::when;

/// `payload.kind` of a time-period node.
pub const PERIOD_KIND: &str = "period";

/// The entity types a fact can link to. Anything else reads as `thing`.
pub const ENTITY_TYPES: &[&str] = &[
    "person",
    "place",
    "organization",
    "event",
    "activity",
    "topic",
    "thing",
];

/// The role of a fact → period edge (`edges.role`); entity edges carry
/// their entity type.
pub const TIME_ROLE: &str = "time";

/// The entity type for a model-written `type` (case-insensitive, a few
/// common synonyms), `thing` when it is missing or unknown.
pub fn entity_type(raw: Option<&str>) -> &'static str {
    let t = raw.unwrap_or("").trim().to_lowercase();
    let t = match t.as_str() {
        "people" | "human" | "pet" | "animal" => {
            return if t == "pet" || t == "animal" {
                "thing"
            } else {
                "person"
            };
        }
        "location" | "city" | "country" => "place",
        "org" | "company" | "organisation" | "institution" | "group" => "organization",
        "hobby" | "sport" => "activity",
        "concept" | "subject" => "topic",
        "object" | "item" | "product" => "thing",
        other => other,
    };
    ENTITY_TYPES
        .iter()
        .find(|e| **e == t)
        .copied()
        .unwrap_or("thing")
}

/// Words that never make two names different.
const DROPPED: &[&str] = &[
    "the", "a", "an", "my", "his", "her", "their", "our", "your", "its",
];

/// Same-meaning words, mapped to one form.
fn synonym(word: &str) -> &str {
    match word {
        "kid" | "kids" | "children" | "child" => "child",
        "mom" | "mum" | "mommy" | "mummy" | "mother" => "mother",
        "dad" | "daddy" | "father" => "father",
        "grandma" | "granny" | "grandmother" => "grandmother",
        "grandpa" | "grandfather" => "grandfather",
        "hubby" | "husband" => "husband",
        "bf" | "boyfriend" => "boyfriend",
        "gf" | "girlfriend" => "girlfriend",
        "parents" | "parent" | "folks" => "parent",
        "doggo" | "puppy" | "dog" => "dog",
        "kitten" | "kitty" | "cat" => "cat",
        "colour" => "color",
        "centre" => "center",
        other => other,
    }
}

/// One word of a name as compared: lowercase, possessive and plural `s`
/// removed (words of four or more letters, not `-ss`, `-us`, `-is`), then
/// the synonym map.
fn key_word(word: &str) -> String {
    let w = word.to_lowercase();
    let w = w
        .strip_suffix("'s")
        .or_else(|| w.strip_suffix("’s"))
        .or_else(|| w.strip_suffix('\''))
        .or_else(|| w.strip_suffix('’'))
        .unwrap_or(&w)
        .to_string();
    let mapped = synonym(&w);
    if mapped != w {
        return mapped.to_string();
    }
    let singular = if w.chars().count() >= 4
        && w.ends_with('s')
        && !(w.ends_with("ss") || w.ends_with("us") || w.ends_with("is"))
    {
        let stem = &w[..w.len() - 1];
        // "classes" → "class", "boxes" → "box"; "parties" → "party".
        if let Some(s) = stem.strip_suffix("ie") {
            format!("{s}y")
        } else if stem.ends_with("sse") || stem.ends_with("xe") || stem.ends_with("che") {
            stem[..stem.len() - 1].to_string()
        } else {
            stem.to_string()
        }
    } else {
        w
    };
    synonym(&singular).to_string()
}

/// The words of a name as compared (see [`entity_key`]).
pub fn key_words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '’'))
        .map(|w| w.trim_matches(|c| c == '\'' || c == '’'))
        .filter(|w| !w.is_empty())
        .filter(|w| !DROPPED.contains(&w.to_lowercase().as_str()))
        .map(key_word)
        .filter(|w| !w.is_empty())
        .collect()
}

/// The key two names share when they mean the same entity: "Ana's Kids",
/// "ana's children" and "the kids of Ana"… the first two at least ("ana
/// child"). `None` for a name with no words left.
pub fn entity_key(name: &str) -> Option<String> {
    let words = key_words(name);
    (!words.is_empty()).then(|| words.join(" "))
}

/// What a document tag links to: a year tag ("2023") to that year, any
/// other tag to the topic it names.
#[derive(Debug, Clone, PartialEq)]
pub enum TagLink {
    /// A period, as an inclusive `YYYY-MM-DD` range.
    Period(String, String),
    /// A topic entity, by name.
    Topic(String),
}

/// The link a document tag makes (`None` for a blank tag).
pub fn tag_link(tag: &str) -> Option<TagLink> {
    let t = tag.trim();
    if t.is_empty() {
        return None;
    }
    if t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()) {
        return Some(TagLink::Period(format!("{t}-01-01"), format!("{t}-12-31")));
    }
    Some(TagLink::Topic(t.to_string()))
}

/// The graph-key of an entity (`graph_keys.key`).
pub fn entity_graph_key(key: &str) -> String {
    format!("e:{key}")
}

/// The graph-key of a period: `p:2023-07` or `p:2023`.
pub fn period_graph_key(period: &str) -> String {
    format!("p:{period}")
}

/// Most months a range may span and still link to its months; a longer
/// range links to its years (at most [`MAX_YEARS`]), a longer one to none.
const MAX_MONTHS: i64 = 3;
const MAX_YEARS: i64 = 3;

/// The periods a date range (`YYYY-MM-DD`, inclusive) links to: its months
/// (`2023-07`) for a range of up to three months, else its years (`2023`)
/// for up to three years, else none.
pub fn period_keys(from: &str, to: &str) -> Vec<String> {
    let ym = |s: &str| -> Option<(i64, i64)> {
        Some((s.get(..4)?.parse().ok()?, s.get(5..7)?.parse().ok()?))
    };
    let (Some((y1, m1)), Some((y2, m2))) = (ym(from), ym(to)) else {
        return Vec::new();
    };
    let (a, b) = (y1 * 12 + m1 - 1, y2 * 12 + m2 - 1);
    if b < a {
        return Vec::new();
    }
    if b - a < MAX_MONTHS {
        (a..=b)
            .map(|i| format!("{:04}-{:02}", i.div_euclid(12), i.rem_euclid(12) + 1))
            .collect()
    } else if y2 - y1 < MAX_YEARS {
        (y1..=y2).map(|y| format!("{y:04}")).collect()
    } else {
        Vec::new()
    }
}

/// A readable label for a period key: `July 2023`, `2023`.
pub fn period_label(period: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    match (
        period.get(..4),
        period.get(5..7).and_then(|m| m.parse::<usize>().ok()),
    ) {
        (Some(y), Some(m)) if (1..=12).contains(&m) => format!("{} {y}", MONTHS[m - 1]),
        _ => period.to_string(),
    }
}

/// SQL `LIKE` patterns over period graph-keys for the periods `query`
/// mentions: a year (`p:2023` and its months), a month with or without a
/// year (`p:2023-07`, `p:%-07`), a season (its three months). Relative
/// expressions ("last summer") resolve against `today`, a `YYYY-MM-DD` date.
pub fn query_period_patterns(query: &str, today: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let mut out: Vec<String> = Vec::new();
    let mut push = |p: String| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    let year_at = |i: usize| -> Option<&str> {
        words
            .get(i)
            .copied()
            .filter(|w| w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit()))
            .filter(|w| ("1900".."2201").contains(w))
    };
    let is_day = |i: usize| {
        words.get(i).is_some_and(|w| {
            w.len() <= 4
                && w.trim_end_matches(char::is_alphabetic)
                    .parse::<u32>()
                    .is_ok_and(|d| (1..=31).contains(&d))
        })
    };
    // The year that goes with a month at `i`: right after it, or after its
    // day ("March 8, 2026").
    let month_year =
        |i: usize| year_at(i + 1).or_else(|| is_day(i + 1).then(|| year_at(i + 2)).flatten());
    for (i, w) in words.iter().enumerate() {
        if let Some(y) = year_at(i) {
            // A year names itself and its months, unless a month or season
            // before it already narrowed it.
            let narrowed = (i > 0
                && (month_number(words[i - 1]).is_some() || season(words[i - 1]).is_some()))
                || (i > 1 && is_day(i - 1) && month_number(words[i - 2]).is_some());
            if !narrowed {
                push(period_graph_key(y));
                push(period_graph_key(&format!("{y}-%")));
            }
        } else if let Some(m) = month_number(w) {
            // "may" is also a verb: only with a year, a day or "in" near it.
            let next_year = month_year(i);
            if *w == "may"
                && next_year.is_none()
                && !is_day(i + 1)
                && !(i > 0 && words[i - 1] == "in")
            {
                continue;
            }
            match next_year {
                Some(y) => push(period_graph_key(&format!("{y}-{m:02}"))),
                None => push(period_graph_key(&format!("%-{m:02}"))),
            }
        } else if let Some(months) = season(w) {
            let prev = if i > 0 { words[i - 1] } else { "" };
            let year = year_at(i + 1);
            let resolved = match (prev, year, day_of(today)) {
                (_, Some(y), Some(d)) => when::resolve(&format!("{w} {y}"), d),
                ("last" | "this" | "next", None, Some(d)) => {
                    when::resolve(&format!("{prev} {w}"), d)
                }
                _ => None,
            };
            match resolved {
                Some(span) => {
                    let (from, to) = span.bounds();
                    for p in period_keys(&from, &to) {
                        push(period_graph_key(&p));
                    }
                }
                None => {
                    for m in months {
                        push(period_graph_key(&format!("%-{m:02}")));
                    }
                }
            }
        }
    }
    out
}

fn day_of(date: &str) -> Option<i64> {
    when::day_number(date)
}

fn month_number(word: &str) -> Option<u32> {
    const MONTHS: [&str; 12] = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ];
    MONTHS
        .iter()
        .position(|m| *m == word || (word.len() == 3 && m.starts_with(word)))
        .map(|p| p as u32 + 1)
}

fn season(word: &str) -> Option<[u32; 3]> {
    Some(match word {
        "spring" => [3, 4, 5],
        "summer" => [6, 7, 8],
        "autumn" | "fall" => [9, 10, 11],
        "winter" => [12, 1, 2],
        _ => return None,
    })
}

/// How much a shared node counts, from how many facts link to it
/// (`degree`) out of all facts in the graph (`total`): 1 for a node only
/// one fact links to, falling to 0 for a node every fact links to
/// (`ln(total / degree) / ln(total)`, an inverse document frequency scaled
/// to 0..1).
pub fn node_weight(degree: usize, total: usize) -> f64 {
    if degree == 0 || total <= 1 {
        return if degree == 0 { 0.0 } else { 1.0 };
    }
    let w = (total as f64 / degree as f64).ln() / (total as f64).ln();
    w.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_mean_the_same_share_a_key() {
        assert_eq!(entity_key("Ana's kids"), entity_key("ana's children"));
        assert_eq!(entity_key("Ana's kids").unwrap(), "ana child");
        assert_eq!(
            entity_key("The Riverside Shelter"),
            entity_key("riverside shelter")
        );
        assert_eq!(entity_key("pottery classes"), entity_key("Pottery class"));
        assert_eq!(entity_key("my mom"), entity_key("Mother"));
        assert_eq!(entity_key("parties").unwrap(), "party");
        assert_eq!(entity_key("boxes").unwrap(), "box");
        // Not merged: different things.
        assert_ne!(entity_key("Ana's family"), entity_key("family"));
        assert_ne!(entity_key("Ana"), entity_key("Ana's kids"));
        // Short words and -ss / -us / -is words keep their s.
        assert_eq!(entity_key("bus").unwrap(), "bus");
        assert_eq!(entity_key("glass").unwrap(), "glass");
        assert_eq!(entity_key("tennis").unwrap(), "tennis");
        assert_eq!(entity_key("the"), None);
    }

    #[test]
    fn types_are_a_fixed_set() {
        assert_eq!(entity_type(Some("Person")), "person");
        assert_eq!(entity_type(Some("company")), "organization");
        assert_eq!(entity_type(Some("pet")), "thing");
        assert_eq!(entity_type(Some("weird")), "thing");
        assert_eq!(entity_type(None), "thing");
    }

    #[test]
    fn ranges_link_to_months_or_years() {
        assert_eq!(period_keys("2023-07-08", "2023-07-09"), ["2023-07"]);
        assert_eq!(
            period_keys("2023-12-01", "2024-02-29"),
            ["2023-12", "2024-01", "2024-02"]
        );
        assert_eq!(period_keys("2023-01-01", "2023-12-31"), ["2023"]);
        assert_eq!(
            period_keys("2018-01-01", "2021-12-31"),
            Vec::<String>::new()
        );
        assert_eq!(period_keys("x", "2023-01-01"), Vec::<String>::new());
        assert_eq!(period_label("2023-07"), "July 2023");
        assert_eq!(period_label("2023"), "2023");
    }

    #[test]
    fn queries_name_periods() {
        let t = "2026-12-08";
        assert_eq!(
            query_period_patterns("What did Ana do in July 2023?", t),
            ["p:2023-07"]
        );
        assert_eq!(
            query_period_patterns("What happened in 2023?", t),
            ["p:2023", "p:2023-%"]
        );
        assert_eq!(
            query_period_patterns("plans for the summer?", t),
            ["p:%-06", "p:%-07", "p:%-08"]
        );
        assert_eq!(
            query_period_patterns("What did Ana do last summer?", t),
            ["p:2026-06", "p:2026-07", "p:2026-08"]
        );
        assert_eq!(
            query_period_patterns("What did Kim do on March 8, 2026?", t),
            ["p:2026-03"]
        );
        // "may" the verb is not a month.
        assert!(query_period_patterns("Where may Ana go?", t).is_empty());
        assert_eq!(query_period_patterns("in May", t), ["p:%-05"]);
    }

    #[test]
    fn hubs_count_little() {
        assert_eq!(node_weight(1, 500), 1.0);
        assert!(node_weight(250, 500) < 0.12);
        assert_eq!(node_weight(500, 500), 0.0);
        assert!(node_weight(5, 500) > node_weight(50, 500));
        assert_eq!(node_weight(0, 500), 0.0);
    }
}
