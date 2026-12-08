//! What the fact extractor reads for one dialogue turn: the new message, the
//! date it was said, and the turns just before it in the same session.
//!
//! The extractor needs all three. Without the date it can't turn "last
//! Saturday" into a date; without the earlier turns it can't tell who "she"
//! is or what "it" refers to, and writes facts that make no sense on their
//! own. The format is plain text, read by the extraction prompt (see
//! `infrastructure::llm`).

use crate::domain::models::Episode;

/// Heading of the earlier turns in [`extractor_input`].
pub const CONTEXT_HEADING: &str = "Earlier in this conversation (context only):";
/// Heading of the new message in [`extractor_input`].
pub const MESSAGE_HEADING: &str = "New message (extract facts from this):";

/// The date part (`YYYY-MM-DD`) of a timestamp, or the whole string when it
/// doesn't start with one.
fn date_of(timestamp: &str) -> &str {
    let b = timestamp.as_bytes();
    let is_date = b.len() >= 10
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit);
    if is_date { &timestamp[..10] } else { timestamp }
}

/// When an episode was said: the caller's timestamp, else when it was stored.
fn said_at(episode: &Episode) -> Option<&str> {
    episode
        .occurred_at
        .as_deref()
        .or(episode.created_at.as_deref())
        .filter(|s| !s.trim().is_empty())
}

/// The extractor input for `message`, said at `message_time` (the caller's
/// timestamp, or now), after the `context` turns of its session (oldest
/// first). Earlier turns are labelled with their date, so a fact about an
/// earlier day keeps that day.
pub fn extractor_input(message: &str, message_time: &str, context: &[Episode]) -> String {
    let mut out = format!(
        "Message date: {} (resolve relative dates such as \"yesterday\" or \"last week\" \
         against it)\n\n",
        date_of(message_time)
    );
    if !context.is_empty() {
        out.push_str(CONTEXT_HEADING);
        out.push('\n');
        for turn in context {
            match said_at(turn) {
                Some(at) => out.push_str(&format!("[{}] ", date_of(at))),
                None => out.push_str("- "),
            }
            out.push_str(turn.raw_dialogue.trim());
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str(MESSAGE_HEADING);
    out.push('\n');
    out.push_str(message.trim());
    out
}

/// Today's UTC date as `YYYY-MM-DD`: the date of a turn the caller didn't
/// timestamp (a live conversation is said when it is pushed).
pub fn today_utc() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    civil_date(secs.div_euclid(86_400))
}

/// The proleptic Gregorian date of `days` since 1970-01-01 (H. Hinnant's
/// `civil_from_days`).
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::models::{SessionId, TenantId};

    fn turn(text: &str, at: Option<&str>) -> Episode {
        Episode {
            id: None,
            tenant_id: TenantId("t".into()),
            session_id: SessionId("s".into()),
            raw_dialogue: text.into(),
            ccl: "reality".into(),
            created_at: Some("2026-12-07 10:00:00".into()),
            occurred_at: at.map(str::to_string),
        }
    }

    #[test]
    fn input_carries_date_context_and_message() {
        let input = extractor_input(
            "Caroline: I went there yesterday.",
            "2023-05-08T13:56:00",
            &[
                turn("Melanie: How was the support group?", Some("2023-05-08")),
                turn("Caroline: Which one?", None),
            ],
        );
        assert!(input.starts_with("Message date: 2023-05-08 "), "{input}");
        let ctx = input.find(CONTEXT_HEADING).unwrap();
        let msg = input.find(MESSAGE_HEADING).unwrap();
        assert!(ctx < msg, "context comes before the message");
        assert!(input.contains("[2023-05-08] Melanie: How was the support group?"));
        // An earlier turn without a timestamp is dated by when it was stored.
        assert!(input.contains("[2026-12-07] Caroline: Which one?"));
        assert!(input.ends_with("Caroline: I went there yesterday."));
    }

    #[test]
    fn no_context_means_no_context_section() {
        let input = extractor_input("hello", "2026-01-31", &[]);
        assert!(!input.contains(CONTEXT_HEADING));
        assert!(input.contains("Message date: 2026-01-31"));
        assert!(input.ends_with("hello"));
    }

    #[test]
    fn free_form_timestamps_pass_through() {
        let input = extractor_input("x", "8 May 2023", &[]);
        assert!(input.starts_with("Message date: 8 May 2023 "));
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(19_723), "2024-01-01");
        assert_eq!(civil_date(19_782), "2024-02-29");
        assert_eq!(civil_date(-1), "1969-12-31");
        assert_eq!(today_utc().len(), 10);
    }
}
