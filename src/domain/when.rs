//! Relative time expressions, resolved in code.
//!
//! The extractor used to turn "two weekends ago" into a date itself, and a
//! wrong date was then stored for good with the original words gone. Now it
//! copies the expression as said ([`ExtractedFact::when`]), and
//! [`anchor_fact`] keeps it in the fact with the date it was said and, when
//! the expression is one of the common forms below, the dates it means:
//!
//! `Ana went hiking two weekends ago ("two weekends ago", said 2023-07-17
//! = 2023-07-08 to 2023-07-09).`
//!
//! Resolved relative forms: today / tonight, yesterday, the day before
//! yesterday, tomorrow, N days ago, in N days, last / this / next week, N
//! weeks ago, last / this weekend, N weekends ago, last / next <weekday>
//! (also abbreviated: "last Fri", "last Tues"), last / this / next month, N
//! months ago, last / this / next year, N years ago, a few (or several)
//! days / weeks / months / years ago, earlier this week / month / year, and
//! seasons (this / last / next summer, summer 2023). Hedges ("about five
//! years ago", "around last May") are ignored. Absolute forms resolve too:
//! a year (2020), a month (May, May 2023, the end of March), a day (May 24,
//! 24 May 2023, June 14th); a month or day without a year is in the year it
//! was said. Anything else ("recently", a bare "Saturday", whose direction
//! is unknown) is kept with its anchor date only.
//!
//! Weeks run Monday to Sunday; a weekend is Saturday and Sunday; "last
//! weekend" is the latest weekend that ended before the day it was said.
//! "This week" is the whole week (a plan for later in the week is in it);
//! "earlier this week" ends on the day it was said. Seasons are
//! meteorological, northern hemisphere: spring March to May, summer June to
//! August, autumn September to November, winter December to February.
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

/// The day number (days since 1970-01-01) of a `YYYY-MM-DD…` date.
pub fn day_number(date: &str) -> Option<i64> {
    parse_day(date)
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
    let full = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ];
    if let Some(p) = full.iter().position(|d| *d == w) {
        return Some(p as i64);
    }
    Some(match word {
        "mon" => 0,
        "tue" | "tues" => 1,
        "wed" => 2,
        "thu" | "thur" | "thurs" => 3,
        "fri" => 4,
        "sat" => 5,
        "sun" => 6,
        _ => return None,
    })
}

/// January = 1 … December = 12, full or abbreviated.
fn month_named(word: &str) -> Option<i64> {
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
    if let Some(p) = MONTHS.iter().position(|m| *m == word) {
        return Some(p as i64 + 1);
    }
    let abbrev = match word {
        "sept" => "sep",
        w if w.len() == 3 => w,
        _ => return None,
    };
    MONTHS
        .iter()
        .position(|m| m.starts_with(abbrev))
        .map(|p| p as i64 + 1)
}

/// A plausible four-digit year.
fn year_named(word: &str) -> Option<i64> {
    (word.len() == 4)
        .then(|| word.parse::<i64>().ok())
        .flatten()
        .filter(|y| (1900..=2200).contains(y))
}

/// A day of the month: `14`, `14th`, `1st`, `22nd`, `3rd`.
fn day_named(word: &str) -> Option<i64> {
    let digits = word
        .strip_suffix("st")
        .or_else(|| word.strip_suffix("nd"))
        .or_else(|| word.strip_suffix("rd"))
        .or_else(|| word.strip_suffix("th"))
        .unwrap_or(word);
    (digits.len() <= 2)
        .then(|| digits.parse::<i64>().ok())
        .flatten()
        .filter(|d| (1..=31).contains(d))
}

/// The day number of a calendar date, if it exists.
fn date(y: i64, m: i64, d: i64) -> Option<i64> {
    let days = days_from_civil(y, m, d);
    (civil(days) == (y, m, d)).then_some(days)
}

/// Which part of a month: early (1–10), mid (11–20), late (21–end).
fn month_part(word: &str) -> Option<u8> {
    Some(match word {
        "early" | "beginning" | "start" => 0,
        "mid" | "middle" => 1,
        "late" | "end" => 2,
        _ => return None,
    })
}

fn part_of_month(y: i64, m: i64, part: u8) -> Span {
    let (first, last) = Span::Month(y, m).bounds();
    let (first, last) = (
        parse_day(&first).unwrap_or(0),
        parse_day(&last).unwrap_or(0),
    );
    match part {
        0 => Span::Days(first, first + 9),
        1 => Span::Days(first + 10, first + 19),
        _ => Span::Days(first + 20, last),
    }
}

/// 0 spring, 1 summer, 2 autumn, 3 winter.
fn season_named(word: &str) -> Option<i64> {
    Some(match word {
        "spring" => 0,
        "summer" => 1,
        "autumn" | "fall" => 2,
        "winter" => 3,
        _ => return None,
    })
}

/// The season `s` that starts in year `y` (winter: December `y` to
/// February `y + 1`).
fn season_in(s: i64, y: i64) -> Span {
    let (from, to) = match s {
        0 => (date(y, 3, 1), date(y, 5, 31)),
        1 => (date(y, 6, 1), date(y, 8, 31)),
        2 => (date(y, 9, 1), date(y, 11, 30)),
        _ => (date(y, 12, 1), date(y + 1, 3, 1).map(|d| d - 1)),
    };
    Span::Days(from.unwrap_or(0), to.unwrap_or(0))
}

fn span_start(span: &Span) -> i64 {
    parse_day(&span.bounds().0).unwrap_or(0)
}

fn span_end(span: &Span) -> i64 {
    parse_day(&span.bounds().1).unwrap_or(0)
}

/// `this` (`by = 0`: the one containing `d`, else the next to start), `last`
/// (`-1`: the latest that ended before `d`) or `next` (`1`: the first to
/// start after `d`) season `s`.
fn season_shift(s: i64, d: i64, by: i64) -> Span {
    let y = civil(d).0;
    // Every instance around `d`, oldest first.
    let around: Vec<Span> = (y - 2..=y + 1).map(|yy| season_in(s, yy)).collect();
    match by {
        0 => around
            .iter()
            .find(|sp| span_end(sp) >= d)
            .cloned()
            .unwrap_or_else(|| season_in(s, y)),
        b if b < 0 => around
            .iter()
            .rev()
            .find(|sp| span_end(sp) < d)
            .cloned()
            .unwrap_or_else(|| season_in(s, y - 1)),
        _ => around
            .iter()
            .find(|sp| span_start(sp) > d)
            .cloned()
            .unwrap_or_else(|| season_in(s, y + 1)),
    }
}

/// An absolute date expression (no direction needed): a year, a month, a
/// part of a month, a day, with or without a year; a season with a year.
fn absolute(words: &[&str], said: i64) -> Option<Span> {
    let said_year = civil(said).0;
    let span = match words {
        [y] if year_named(y).is_some() => Span::Year(year_named(y)?),
        [m] if month_named(m).is_some() => Span::Month(said_year, month_named(m)?),
        [m, y] if month_named(m).is_some() && year_named(y).is_some() => {
            Span::Month(year_named(y)?, month_named(m)?)
        }
        [p, m] if month_part(p).is_some() && month_named(m).is_some() => {
            part_of_month(said_year, month_named(m)?, month_part(p)?)
        }
        [p, m, y] if month_part(p).is_some() && month_named(m).is_some() => {
            part_of_month(year_named(y)?, month_named(m)?, month_part(p)?)
        }
        [m, dd] if month_named(m).is_some() && day_named(dd).is_some() => {
            Span::Day(date(said_year, month_named(m)?, day_named(dd)?)?)
        }
        [dd, m] if month_named(m).is_some() && day_named(dd).is_some() => {
            Span::Day(date(said_year, month_named(m)?, day_named(dd)?)?)
        }
        [m, dd, y] if month_named(m).is_some() && day_named(dd).is_some() => {
            Span::Day(date(year_named(y)?, month_named(m)?, day_named(dd)?)?)
        }
        [dd, m, y] if month_named(m).is_some() && day_named(dd).is_some() => {
            Span::Day(date(year_named(y)?, month_named(m)?, day_named(dd)?)?)
        }
        [s, y] if season_named(s).is_some() && year_named(y).is_some() => {
            season_in(season_named(s)?, year_named(y)?)
        }
        _ => return None,
    };
    Some(span)
}

/// "A few" / "several" units before `d`, as a range: two to four (days:
/// two to five) units back.
fn few_ago(unit: &str, d: i64) -> Option<Span> {
    let from_to = |a: &Span, b: &Span| Span::Days(span_start(a), span_end(b));
    Some(match unit {
        "day" | "days" => Span::Days(d - 5, d - 2),
        "week" | "weeks" => from_to(&week_of(d - 28), &week_of(d - 14)),
        "month" | "months" => from_to(&month_shift(d, -4), &month_shift(d, -2)),
        "year" | "years" => from_to(&year_shift(d, -4), &year_shift(d, -2)),
        _ => return None,
    })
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
    let mut words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| {
            !w.is_empty()
                && !matches!(
                    *w,
                    "the"
                        | "of"
                        | "on"
                        | "past"
                        | "just"
                        | "about"
                        | "around"
                        | "roughly"
                        | "approximately"
                        | "almost"
                        | "nearly"
                        | "some"
                        | "over"
                        | "during"
                        | "by"
                )
        })
        .collect();
    // "in May", "in the summer" (but "in 3 days" keeps its "in").
    if words.len() >= 2 && words[0] == "in" && number(words[1]).is_none() {
        words.remove(0);
    }
    let d = said;
    // "this past weekend", "the past week": the hedge filter above drops
    // "past", which would leave "this weekend" (the coming one).
    let past = lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == "past" || w == "previous");
    if past && let Some(span) = past_span(&words, d) {
        return Some(span);
    }
    let span = resolve_words(&words, d)?;
    // A phrase that looks back never means a day after it was said.
    let looks_back = past
        || words
            .iter()
            .any(|w| matches!(*w, "last" | "ago" | "yesterday" | "earlier"));
    if looks_back && span_end(&span) > d {
        let start = span_start(&span);
        return (start <= d).then_some(Span::Days(start, d));
    }
    Some(span)
}

/// "this past …" / "the past …" said on day `d`: the one that ended on or
/// before `d`, or (week, month, year) the stretch up to `d`.
fn past_span(words: &[&str], d: i64) -> Option<Span> {
    let rest = match words {
        ["this", rest @ ..] => rest,
        rest => rest,
    };
    Some(match rest {
        ["weekend"] => {
            if weekday(d) == 6 {
                // Said on the Sunday: the weekend that ends today.
                Span::Days(d - 1, d)
            } else {
                weekend_before(d, 1)
            }
        }
        ["week"] => Span::Days(d - 6, d),
        ["month"] => Span::Days(d - 29, d),
        ["year"] => Span::Days(d - 364, d),
        [day] if weekday_named(day).is_some() => {
            let target = weekday_named(day)?;
            let back = (weekday(d) - target - 1).rem_euclid(7) + 1;
            Span::Day(d - back)
        }
        [other] if season_named(other).is_some() || month_named(other).is_some() => {
            return resolve_words(&["last", other], d);
        }
        _ => return None,
    })
}

fn resolve_words(words: &[&str], d: i64) -> Option<Span> {
    if let Some(span) = absolute(words, d) {
        return Some(span);
    }
    let span = match words {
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
        ["this", "week"] => week_of(d),
        ["earlier", "this", "week"] => Span::Days(span_start(&week_of(d)), d),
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
        ["this", "month"] => month_shift(d, 0),
        ["earlier", "this", "month"] => Span::Days(span_start(&month_shift(d, 0)), d),
        ["next", "month"] => month_shift(d, 1),
        ["last", "year"] => year_shift(d, -1),
        ["this", "year"] => year_shift(d, 0),
        ["earlier", "this", "year"] => Span::Days(span_start(&year_shift(d, 0)), d),
        [s] if season_named(s).is_some() => season_shift(season_named(s)?, d, 0),
        ["this", s] if season_named(s).is_some() => season_shift(season_named(s)?, d, 0),
        ["last", s] if season_named(s).is_some() => season_shift(season_named(s)?, d, -1),
        ["next", s] if season_named(s).is_some() => season_shift(season_named(s)?, d, 1),
        ["a", "few", unit, "ago"] | ["few" | "several", unit, "ago"]
            if few_ago(unit, d).is_some() =>
        {
            few_ago(unit, d)?
        }
        [dir @ ("last" | "this" | "next"), m] if month_named(m).is_some() => {
            let m = month_named(m)?;
            let (y, cur) = (civil(d).0, civil(d).1);
            let y = match *dir {
                "last" if m >= cur => y - 1,
                "next" if m <= cur => y + 1,
                _ => y,
            };
            Span::Month(y, m)
        }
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

/// Whether `phrase` was actually said in `text` (case, punctuation and
/// spacing aside). The extractor must copy a time expression word for word;
/// one it made up ("this weekend" for a message that only says "weekend")
/// would anchor the fact to the wrong dates.
pub fn said_in(phrase: &str, text: &str) -> bool {
    // An absolute date ("April 20" for "the 20th") means the same whoever
    // normalised it; only a relative phrase must be the speaker's own.
    const RELATIVE: &[&str] = &[
        "this",
        "last",
        "past",
        "next",
        "ago",
        "yesterday",
        "today",
        "tomorrow",
        "tonight",
        "weekend",
        "recently",
        "earlier",
        "later",
        "previous",
        "coming",
    ];
    let relative = phrase
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| RELATIVE.contains(&w));
    if !relative {
        return true;
    }
    let norm = |s: &str| {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let p = norm(phrase);
    !p.is_empty() && format!(" {} ", norm(text)).contains(&format!(" {p} "))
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

    /// Every weekday of the week of Monday 2023-10-16; the weekend before
    /// it is 2023-10-14/15, the one at its end 2023-10-21/22.
    const WEEK: [&str; 7] = [
        "2023-10-16", // Mon
        "2023-10-17",
        "2023-10-18",
        "2023-10-19",
        "2023-10-20", // Fri
        "2023-10-21", // Sat
        "2023-10-22", // Sun
    ];

    #[test]
    fn past_weekend_phrases_never_look_forward() {
        for (i, day) in WEEK.iter().enumerate() {
            let said = parse_day(day).unwrap();
            for phrase in [
                "this past weekend",
                "the past weekend",
                "past weekend",
                "last weekend",
                "over the past weekend",
            ] {
                let span = resolve(phrase, said).unwrap_or_else(|| panic!("{phrase} on {day}"));
                assert!(
                    span_end(&span) <= said,
                    "{phrase} on {day}: {}",
                    span.render()
                );
                let want = match (phrase, i) {
                    // Said on the Sunday, "this past weekend" is the one
                    // ending that day; "last weekend" the one before.
                    (p, 6) if p.contains("past") => "2023-10-21 to 2023-10-22",
                    (_, 6) => "2023-10-14 to 2023-10-15",
                    _ => "2023-10-14 to 2023-10-15",
                };
                assert_eq!(span.render(), want, "{phrase} on {day}");
            }
        }
    }

    #[test]
    fn a_phrase_must_have_been_said() {
        let text = "Ana: Lovely. This past weekend we went to the café!";
        assert!(said_in("this past weekend", text));
        assert!(said_in("This Past  Weekend", text));
        assert!(!said_in("this weekend", text));
        assert!(!said_in("past week", text));
        assert!(said_in("April 20", "I'm off on the 20th"), "absolute: kept");
    }

    #[test]
    fn the_reported_case() {
        // Friday 2023-10-20.
        assert_eq!(
            on("2023-10-20", "this past weekend").unwrap(),
            "2023-10-14 to 2023-10-15"
        );
        let (fact, _) = anchor_fact("Ana went to a café.", "this past weekend", "2023-10-20");
        assert!(fact.contains("= 2023-10-14 to 2023-10-15"), "{fact}");
    }

    #[test]
    fn past_and_last_weekdays_are_before_the_day_said() {
        for day in WEEK {
            let said = parse_day(day).unwrap();
            for name in ["monday", "friday", "saturday", "sunday", "fri", "sat"] {
                for form in ["last", "this past", "past"] {
                    let phrase = format!("{form} {name}");
                    let span =
                        resolve(&phrase, said).unwrap_or_else(|| panic!("{phrase} on {day}"));
                    let end = span_end(&span);
                    assert!(
                        end < said && end >= said - 7,
                        "{phrase} on {day}: {}",
                        span.render()
                    );
                }
            }
        }
        // Friday: "this past Saturday" is the 14th, "this past Friday" the 13th.
        assert_eq!(
            on("2023-10-20", "this past saturday").unwrap(),
            "2023-10-14"
        );
        assert_eq!(on("2023-10-20", "this past friday").unwrap(), "2023-10-13");
        // Sunday: "last Saturday" is the day before.
        assert_eq!(on("2023-10-22", "last saturday").unwrap(), "2023-10-21");
    }

    #[test]
    fn past_stretches_end_on_the_day_said() {
        for day in WEEK {
            let said = parse_day(day).unwrap();
            for phrase in [
                "this past week",
                "the past week",
                "the past month",
                "the past year",
                "earlier this week",
                "earlier this month",
                "last week",
                "last month",
                "yesterday",
                "a few days ago",
                "two weekends ago",
                "this past summer",
            ] {
                let span = resolve(phrase, said).unwrap_or_else(|| panic!("{phrase} on {day}"));
                assert!(
                    span_end(&span) <= said,
                    "{phrase} on {day}: {}",
                    span.render()
                );
            }
        }
        // October: "this past summer" is the summer just gone.
        assert_eq!(
            on("2023-10-20", "this past summer").unwrap(),
            on("2023-10-20", "last summer").unwrap()
        );
        // Forward phrases are untouched.
        assert_eq!(
            on("2023-10-20", "this weekend").unwrap(),
            "2023-10-21 to 2023-10-22"
        );
        assert_eq!(on("2023-10-20", "next friday").unwrap(), "2023-10-27");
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
        assert_eq!(on(d, "a few days ago").unwrap(), "2023-05-03 to 2023-05-06");
        assert_eq!(on(d, "last Saturday").unwrap(), "2023-05-06");
        assert_eq!(on(d, "last Monday").unwrap(), "2023-05-01");
        assert_eq!(on(d, "next Monday").unwrap(), "2023-05-15");
        assert_eq!(on(d, "last week").unwrap(), "2023-05-01 to 2023-05-07");
        assert_eq!(on(d, "two weeks ago").unwrap(), "2023-04-24 to 2023-04-30");
        assert_eq!(on(d, "last month").unwrap(), "2023-04");
        assert_eq!(on("2023-01-15", "last month").unwrap(), "2022-12");
        assert_eq!(on(d, "a couple of months ago").unwrap(), "2023-03");
        assert_eq!(on(d, "last year").unwrap(), "2022");
        assert_eq!(on(d, "last summer").unwrap(), "2022-06-01 to 2022-08-31");
    }

    #[test]
    fn abbreviations_hedges_and_vague_counts() {
        let d = "2023-05-10"; // a Wednesday
        assert_eq!(on(d, "last Fri").unwrap(), "2023-05-05");
        assert_eq!(on(d, "last Tues").unwrap(), "2023-05-09");
        assert_eq!(on(d, "about five years ago").unwrap(), "2018");
        assert_eq!(
            on(d, "around two weeks ago").unwrap(),
            "2023-04-24 to 2023-04-30"
        );
        assert_eq!(on(d, "a few days ago").unwrap(), "2023-05-05 to 2023-05-08");
        assert_eq!(
            on(d, "a few weeks ago").unwrap(),
            "2023-04-10 to 2023-04-30"
        );
        assert_eq!(
            on(d, "several months ago").unwrap(),
            "2023-01-01 to 2023-03-31"
        );
        assert_eq!(
            on(d, "a couple of weeks ago").unwrap(),
            "2023-04-24 to 2023-04-30"
        );
        assert_eq!(on(d, "recently"), None);
        // A bare weekday could be either way: left unresolved.
        assert_eq!(on(d, "on Saturday"), None);
    }

    #[test]
    fn this_week_and_earlier_this_week() {
        // Wednesday 2023-08-23.
        let d = "2023-08-23";
        assert_eq!(on(d, "this week").unwrap(), "2023-08-21 to 2023-08-27");
        assert_eq!(
            on(d, "earlier this week").unwrap(),
            "2023-08-21 to 2023-08-23"
        );
        assert_eq!(
            on(d, "earlier this month").unwrap(),
            "2023-08-01 to 2023-08-23"
        );
    }

    #[test]
    fn seasons() {
        assert_eq!(
            on("2023-07-10", "this summer").unwrap(),
            "2023-06-01 to 2023-08-31"
        );
        assert_eq!(
            on("2023-07-10", "last summer").unwrap(),
            "2022-06-01 to 2022-08-31"
        );
        assert_eq!(
            on("2023-09-10", "last summer").unwrap(),
            "2023-06-01 to 2023-08-31"
        );
        assert_eq!(
            on("2023-07-10", "next summer").unwrap(),
            "2024-06-01 to 2024-08-31"
        );
        assert_eq!(
            on("2023-03-10", "this summer").unwrap(),
            "2023-06-01 to 2023-08-31"
        );
        assert_eq!(
            on("2024-01-10", "this winter").unwrap(),
            "2023-12-01 to 2024-02-29"
        );
        assert_eq!(
            on("2023-07-10", "in the summer").unwrap(),
            "2023-06-01 to 2023-08-31"
        );
        assert_eq!(
            on("2023-07-10", "summer 2021").unwrap(),
            "2021-06-01 to 2021-08-31"
        );
    }

    #[test]
    fn absolute_dates() {
        let d = "2026-03-02";
        assert_eq!(on(d, "2020").unwrap(), "2020");
        assert_eq!(on(d, "in 2020").unwrap(), "2020");
        assert_eq!(on(d, "in May").unwrap(), "2026-05");
        assert_eq!(on(d, "May 2023").unwrap(), "2023-05");
        assert_eq!(on(d, "May 24").unwrap(), "2026-05-24");
        assert_eq!(on(d, "June 14th").unwrap(), "2026-06-14");
        assert_eq!(on(d, "24 May 2023").unwrap(), "2023-05-24");
        assert_eq!(
            on(d, "the end of March").unwrap(),
            "2026-03-21 to 2026-03-31"
        );
        assert_eq!(
            on(d, "early April 2025").unwrap(),
            "2025-04-01 to 2025-04-10"
        );
        assert_eq!(on(d, "last May").unwrap(), "2025-05");
        assert_eq!(on(d, "next February").unwrap(), "2027-02");
        assert_eq!(on(d, "February 30"), None);
        assert_eq!(on(d, "in 3 days").unwrap(), "2026-03-05");
    }

    #[test]
    fn anchoring_keeps_the_phrase_and_the_date() {
        let (fact, rec) = anchor_fact(
            "Ana went hiking two weekends ago.",
            "two weekends ago",
            "2023-07-17T10:00:00",
        );
        assert_eq!(
            fact,
            "Ana went hiking two weekends ago (\"two weekends ago\", said 2023-07-17 = \
             2023-07-08 to 2023-07-09)."
        );
        let rec = rec.unwrap();
        assert_eq!(rec["from"], "2023-07-08");
        assert_eq!(rec["to"], "2023-07-09");

        let (fact, rec) = anchor_fact("Ana moved recently", "recently", "2023-07-17");
        assert_eq!(fact, "Ana moved recently (\"recently\", said 2023-07-17).");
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
