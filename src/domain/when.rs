//! Relative time expressions, resolved in code.
//!
//! The extractor used to turn "two weekends ago" into a date itself, and a
//! wrong date was then stored for good with the original words gone. Now it
//! copies the expression as said ([`ExtractedFact::when`]), and
//! [`anchor_fact`] keeps it in the fact with the date it was said and, when
//! the expression is one of the common forms below, the dates it means:
//!
//! `Melanie went camping two weekends ago ("two weekends ago", said 2023-07-17
//! = 2023-07-08 to 2023-07-09).`
//!
//! Resolved forms: today / tonight, yesterday, the day before yesterday,
//! tomorrow, N days ago, in N days, last / this / next week, N weeks ago,
//! last / this weekend, N weekends ago, last / next <weekday>, last / this /
//! next month, N months ago, last / this / next year, N years ago. Anything
//! else ("last summer", "recently") is kept with its anchor date only.
//!
//! Weeks run Monday to Sunday; a weekend is Saturday and Sunday; "last
//! weekend" is the latest weekend that ended before the day it was said.
//!
//! [`ExtractedFact::when`]: crate::domain::ports::ExtractedFact::when

use serde_json::{Value, json};

/// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's
/// `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// (year, month, day) of `days` since 1970-01-01.
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

fn ymd(days: i64) -> String {
    let (y, m, d) = civil(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Monday = 0 … Sunday = 6. 1970-01-01 was a Thursday.
fn weekday(days: i64) -> i64 {
    (days + 3).rem_euclid(7)
}

/// The day number of a `YYYY-MM-DD…` timestamp.
fn parse_day(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = s.get(..4)?.parse().ok()?;
    let m: i64 = s.get(5..7)?.parse().ok()?;
    let d: i64 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    // Reject dates that don't exist (2023-02-30).
    (civil(days) == (y, m, d)).then_some(days)
}

/// What a resolved expression means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Span {
    Day(i64),
    /// Inclusive first and last day.
    Days(i64, i64),
    /// (year, month)
    Month(i64, i64),
    Year(i64),
}

impl Span {
    /// The span as written in a fact: `2023-07-16`, `2023-07-08 to
    /// 2023-07-09`, `2023-06`, `2022`.
    pub fn render(&self) -> String {
        match self {
            Span::Day(d) => ymd(*d),
            Span::Days(a, b) => format!("{} to {}", ymd(*a), ymd(*b)),
            Span::Month(y, m) => format!("{y:04}-{m:02}"),
            Span::Year(y) => format!("{y:04}"),
        }
    }

    /// First and last day, as `YYYY-MM-DD`.
    pub fn bounds(&self) -> (String, String) {
        match self {
            Span::Day(d) => (ymd(*d), ymd(*d)),
            Span::Days(a, b) => (ymd(*a), ymd(*b)),
            Span::Month(y, m) => {
                let first = days_from_civil(*y, *m, 1);
                let (ny, nm) = if *m == 12 { (y + 1, 1) } else { (*y, m + 1) };
                (ymd(first), ymd(days_from_civil(ny, nm, 1) - 1))
            }
            Span::Year(y) => (format!("{y:04}-01-01"), format!("{y:04}-12-31")),
        }
    }
}

fn number(word: &str) -> Option<i64> {
    Some(match word {
        "a" | "an" | "one" => 1,
        "two" | "couple" => 2,
        "three" => 3,
        "four" => 4,
        "five" => 5,
        "six" => 6,
        "seven" => 7,
        "eight" => 8,
        "nine" => 9,
        "ten" => 10,
        "eleven" => 11,
        "twelve" => 12,
        w => return w.parse().ok().filter(|n| (1..=1000).contains(n)),
    })
}

fn weekday_named(word: &str) -> Option<i64> {
    let w = word.strip_suffix('s').unwrap_or(word);
    [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    .iter()
    .position(|d| *d == w)
    .map(|p| p as i64)
}

fn week_of(day: i64) -> Span {
    let monday = day - weekday(day);
    Span::Days(monday, monday + 6)
}

/// The weekend `n` weekends before `day` (n = 1: the latest one that ended
/// before `day`).
fn weekend_before(day: i64, n: i64) -> Span {
    // Latest Sunday strictly before `day`.
    let sunday = day - 1 - (weekday(day - 1) + 1) % 7;
    let sunday = sunday - 7 * (n - 1);
    Span::Days(sunday - 1, sunday)
}

fn month_shift(day: i64, by: i64) -> Span {
    let (y, m, _) = civil(day);
    let idx = y * 12 + (m - 1) + by;
    Span::Month(idx.div_euclid(12), idx.rem_euclid(12) + 1)
}

fn year_shift(day: i64, by: i64) -> Span {
    Span::Year(civil(day).0 + by)
}

/// What `phrase`, said on day `said`, means; `None` for an expression this
/// module doesn't resolve.
pub fn resolve(phrase: &str, said: i64) -> Option<Span> {
    let lower = phrase.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !matches!(*w, "the" | "of" | "on" | "past" | "just"))
        .collect();
    let d = said;
    let span = match words.as_slice() {
        ["today"]
        | ["tonight"]
        | ["earlier", "today"]
        | ["this", "morning" | "afternoon" | "evening"] => Span::Day(d),
        ["yesterday"] | ["last", "night"] | ["yesterday", "morning" | "afternoon" | "evening"] => {
            Span::Day(d - 1)
        }
        ["day", "before", "yesterday"] => Span::Day(d - 2),
        ["tomorrow"] | ["tomorrow", "morning" | "afternoon" | "evening" | "night"] => {
            Span::Day(d + 1)
        }
        ["day", "after", "tomorrow"] => Span::Day(d + 2),

        ["last", "week"] => week_of(d - 7),
        ["this", "week"] | ["earlier", "this", "week"] => week_of(d),
        ["next", "week"] => week_of(d + 7),
        ["last", "weekend"] => weekend_before(d, 1),
        ["this", "weekend"] => {
            if weekday(d) >= 5 {
                weekend_before(d + 2, 1)
            } else {
                let saturday = d + (5 - weekday(d));
                Span::Days(saturday, saturday + 1)
            }
        }
        ["last", "month"] => month_shift(d, -1),
        ["this", "month"] | ["earlier", "this", "month"] => month_shift(d, 0),
        ["next", "month"] => month_shift(d, 1),
        ["last", "year"] => year_shift(d, -1),
        ["this", "year"] | ["earlier", "this", "year"] => year_shift(d, 0),
        ["next", "year"] => year_shift(d, 1),

        ["last", day] if weekday_named(day).is_some() => {
            let target = weekday_named(day)?;
            let back = (weekday(d) - target - 1).rem_euclid(7) + 1;
            Span::Day(d - back)
        }
        ["next", day] if weekday_named(day).is_some() => {
            let target = weekday_named(day)?;
            let ahead = (target - weekday(d) - 1).rem_euclid(7) + 1;
            Span::Day(d + ahead)
        }

        ["in", n, unit] => match (number(n)?, *unit) {
            (n, "day" | "days") => Span::Day(d + n),
            _ => return None,
        },
        [n, unit, "ago"] | ["a", n, unit, "ago"] => {
            let n = number(n)?;
            match *unit {
                "day" | "days" => Span::Day(d - n),
                "week" | "weeks" => week_of(d - 7 * n),
                "weekend" | "weekends" => weekend_before(d, n),
                "month" | "months" => month_shift(d, -n),
                "year" | "years" => year_shift(d, -n),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(span)
}

/// `fact` with its time expression anchored: `phrase` as said, the date it
/// was said (`said`, a `YYYY-MM-DD…` timestamp) and, when [`resolve`]
/// understands it, the dates it means. Also returns the payload record of
/// it (`{"phrase", "said", "from", "to"}`). A blank phrase leaves the fact
/// as it is.
pub fn anchor_fact(fact: &str, phrase: &str, said: &str) -> (String, Option<Value>) {
    let phrase = phrase.trim().trim_matches('"').trim();
    if phrase.is_empty() {
        return (fact.to_string(), None);
    }
    let Some(day) = parse_day(said) else {
        let note = format!("{} (\"{phrase}\", said {said})", trim_end_stop(fact));
        return (note, Some(json!({"phrase": phrase, "said": said})));
    };
    let said_day = ymd(day);
    let body = trim_end_stop(fact);
    match resolve(phrase, day) {
        Some(span) => {
            let (from, to) = span.bounds();
            (
                format!(
                    "{body} (\"{phrase}\", said {said_day} = {}).",
                    span.render()
                ),
                Some(json!({"phrase": phrase, "said": said_day, "from": from, "to": to})),
            )
        }
        None => (
            format!("{body} (\"{phrase}\", said {said_day})."),
            Some(json!({"phrase": phrase, "said": said_day})),
        ),
    }
}

/// An edge date as stored: `YYYY-MM-DD` text, or `None` when `raw` is not
/// a date. Model output is loose ("2020", "2023-07", "2023-07-08T10:00");
/// a bare year or month becomes its first day (`end = false`) or its last
/// day (`end = true`). Stored as text, a bare year would have been kept by
/// SQLite as an integer (the column is declared DATETIME), which recall
/// could not read back.
pub fn normalize_edge_date(raw: &str, end: bool) -> Option<String> {
    let raw = raw.trim();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match raw.len() {
        4 if digits(raw) => {
            let y: i64 = raw.parse().ok()?;
            Some(if end {
                format!("{y:04}-12-31")
            } else {
                format!("{y:04}-01-01")
            })
        }
        7 if digits(&raw[..4]) && raw.as_bytes()[4] == b'-' && digits(&raw[5..]) => {
            let (y, m): (i64, i64) = (raw[..4].parse().ok()?, raw[5..].parse().ok()?);
            if !(1..=12).contains(&m) {
                return None;
            }
            let (from, to) = Span::Month(y, m).bounds();
            Some(if end { to } else { from })
        }
        _ => parse_day(raw).map(ymd),
    }
}

fn trim_end_stop(fact: &str) -> &str {
    fact.trim().trim_end_matches('.')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on(date: &str, phrase: &str) -> Option<String> {
        resolve(phrase, parse_day(date).unwrap()).map(|s| s.render())
    }

    #[test]
    fn calendar_round_trips() {
        for d in [-1, 0, 19_723, 19_782, 20_000] {
            let (y, m, dd) = civil(d);
            assert_eq!(days_from_civil(y, m, dd), d);
        }
        assert_eq!(weekday(parse_day("2023-07-17").unwrap()), 0, "a Monday");
        assert_eq!(parse_day("2023-02-30"), None);
        assert_eq!(parse_day("8 May 2023"), None);
    }

    #[test]
    fn weekends() {
        // Monday 2023-07-17.
        assert_eq!(
            on("2023-07-17", "two weekends ago").unwrap(),
            "2023-07-08 to 2023-07-09"
        );
        assert_eq!(
            on("2023-07-17", "last weekend").unwrap(),
            "2023-07-15 to 2023-07-16"
        );
        // Said on a Sunday: "last weekend" is the one before.
        assert_eq!(
            on("2023-07-16", "last weekend").unwrap(),
            "2023-07-08 to 2023-07-09"
        );
        assert_eq!(
            on("2023-07-17", "this weekend").unwrap(),
            "2023-07-22 to 2023-07-23"
        );
        assert_eq!(
            on("2023-07-15", "this weekend").unwrap(),
            "2023-07-15 to 2023-07-16"
        );
    }

    #[test]
    fn days_weeks_months_years() {
        let d = "2023-05-08"; // a Monday
        assert_eq!(on(d, "yesterday").unwrap(), "2023-05-07");
        assert_eq!(on(d, "The day before yesterday").unwrap(), "2023-05-06");
        assert_eq!(on(d, "3 days ago").unwrap(), "2023-05-05");
        assert_eq!(on(d, "a few days ago"), None);
        assert_eq!(on(d, "last Saturday").unwrap(), "2023-05-06");
        assert_eq!(on(d, "last Monday").unwrap(), "2023-05-01");
        assert_eq!(on(d, "next Monday").unwrap(), "2023-05-15");
        assert_eq!(on(d, "last week").unwrap(), "2023-05-01 to 2023-05-07");
        assert_eq!(on(d, "two weeks ago").unwrap(), "2023-04-24 to 2023-04-30");
        assert_eq!(on(d, "last month").unwrap(), "2023-04");
        assert_eq!(on("2023-01-15", "last month").unwrap(), "2022-12");
        assert_eq!(on(d, "a couple of months ago").unwrap(), "2023-03");
        assert_eq!(on(d, "last year").unwrap(), "2022");
        assert_eq!(on(d, "last summer"), None);
    }

    #[test]
    fn anchoring_keeps_the_phrase_and_the_date() {
        let (fact, rec) = anchor_fact(
            "Melanie went camping two weekends ago.",
            "two weekends ago",
            "2023-07-17T10:00:00",
        );
        assert_eq!(
            fact,
            "Melanie went camping two weekends ago (\"two weekends ago\", said 2023-07-17 = \
             2023-07-08 to 2023-07-09)."
        );
        let rec = rec.unwrap();
        assert_eq!(rec["from"], "2023-07-08");
        assert_eq!(rec["to"], "2023-07-09");

        let (fact, rec) = anchor_fact("Ana moved last summer", "last summer", "2023-07-17");
        assert_eq!(
            fact,
            "Ana moved last summer (\"last summer\", said 2023-07-17)."
        );
        assert!(rec.unwrap().get("from").is_none());

        assert_eq!(
            anchor_fact("Ana paints.", " ", "2023-07-17").0,
            "Ana paints."
        );
        let (fact, _) = anchor_fact("Ana left yesterday", "yesterday", "8 May 2023");
        assert_eq!(fact, "Ana left yesterday (\"yesterday\", said 8 May 2023)");
    }

    #[test]
    fn edge_dates_are_normalised() {
        assert_eq!(normalize_edge_date("2020", false).unwrap(), "2020-01-01");
        assert_eq!(normalize_edge_date("2020", true).unwrap(), "2020-12-31");
        assert_eq!(normalize_edge_date("2024-02", true).unwrap(), "2024-02-29");
        assert_eq!(
            normalize_edge_date(" 2023-07-08T10:00:00 ", false).unwrap(),
            "2023-07-08"
        );
        assert_eq!(normalize_edge_date("2023-13", false), None);
        assert_eq!(normalize_edge_date("summer", false), None);
        assert_eq!(normalize_edge_date("", false), None);
    }

    #[test]
    fn month_bounds() {
        assert_eq!(
            Span::Month(2024, 2).bounds(),
            ("2024-02-01".into(), "2024-02-29".into())
        );
        assert_eq!(
            Span::Month(2023, 12).bounds(),
            ("2023-12-01".into(), "2023-12-31".into())
        );
    }
}
