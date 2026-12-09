//! Choosing the facts a recall returns from a longer ranked candidate list.
//!
//! The fused search ranks each fact on its own, and one dialogue turn often
//! yields several facts that match a query alike ("Ana took the kids to the
//! zoo", "the kids loved the penguins at the zoo"). A question whose answer
//! is spread over many turns ("what has Ana done with her family?") then
//! sees its top k filled with several facts from a few turns while the
//! other turns it needs sit just below the cut. Selection reads
//! `pool_factor × k` candidates and takes at most `turn_cap` facts from any
//! one turn, best first; facts over the cap fill only slots nothing else
//! would, so a recall never returns fewer facts than without it.
//!
//! Measured on the labelled set (0.9): with a cap of 1, the top 10 holds
//! every evidence turn of 2–4 more of its 53 questions on each of four
//! extracted stores, at no cost to single-turn questions; MMR (penalising
//! similarity to facts already picked) and adding a hit's same- or
//! adjacent-turn facts did not help and were not kept.
//!
//! Pure: no storage, no model. The repository supplies the candidates.

/// How a recall picks its k facts from the ranked candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Selection {
    /// Candidates read, as a multiple of k.
    pub pool_factor: usize,
    /// At most this many facts from one source turn; 0 = no cap.
    pub turn_cap: usize,
}

/// Default `turn_cap`.
pub const DEFAULT_TURN_CAP: usize = 1;
/// Default `pool_factor`.
pub const DEFAULT_POOL_FACTOR: usize = 3;
/// Largest accepted `pool_factor`.
pub const MAX_POOL_FACTOR: usize = 10;

impl Default for Selection {
    fn default() -> Self {
        Self {
            pool_factor: DEFAULT_POOL_FACTOR,
            turn_cap: DEFAULT_TURN_CAP,
        }
    }
}

impl Selection {
    /// No cap: the ranked order, cut at k.
    pub fn off() -> Self {
        Self {
            turn_cap: 0,
            ..Self::default()
        }
    }

    /// Whether it changes anything compared with the ranked order.
    pub fn is_active(&self) -> bool {
        self.turn_cap > 0
    }

    /// How many candidates to read for `k` results.
    pub fn pool(&self, k: usize) -> usize {
        if self.is_active() {
            k.saturating_mul(self.pool_factor.clamp(1, MAX_POOL_FACTOR))
        } else {
            k
        }
    }

    /// Reject settings outside their ranges.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (1..=MAX_POOL_FACTOR).contains(&self.pool_factor),
            "pool_factor must be from 1 to {MAX_POOL_FACTOR} (got {})",
            self.pool_factor
        );
        Ok(())
    }
}

/// The indices (into the candidates, best first, given by their source
/// turns) of the at most `k` that `sel` picks, in order: each candidate in
/// ranked order unless its turn already has `turn_cap` picks (a candidate
/// without a turn is never capped); then, if fewer than `k` were picked,
/// the capped ones in ranked order.
pub fn select(turns: &[Option<i64>], k: usize, sel: &Selection) -> Vec<usize> {
    if !sel.is_active() {
        return (0..turns.len().min(k)).collect();
    }
    let mut picked = Vec::with_capacity(k.min(turns.len()));
    let mut skipped = Vec::new();
    let mut per_turn: std::collections::HashMap<i64, usize> = Default::default();
    for (i, turn) in turns.iter().enumerate() {
        if picked.len() == k {
            break;
        }
        match turn {
            Some(t) => {
                let n = per_turn.entry(*t).or_default();
                if *n < sel.turn_cap {
                    *n += 1;
                    picked.push(i);
                } else {
                    skipped.push(i);
                }
            }
            None => picked.push(i),
        }
    }
    let room = k.saturating_sub(picked.len());
    picked.extend(skipped.into_iter().take(room));
    picked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_keeps_the_ranked_order() {
        let turns = [Some(1), Some(1), Some(2)];
        assert_eq!(select(&turns, 2, &Selection::off()), vec![0, 1]);
        assert_eq!(Selection::off().pool(10), 10);
    }

    #[test]
    fn the_cap_makes_room_for_other_turns_and_backfills() {
        let turns = [Some(1), Some(1), None, Some(1), Some(2)];
        let sel = Selection::default();
        assert_eq!(sel.turn_cap, 1);
        assert_eq!(select(&turns, 3, &sel), vec![0, 2, 4]);
        // Fewer eligible than k: capped ones fill the rest, best first.
        assert_eq!(select(&turns, 5, &sel), vec![0, 2, 4, 1, 3]);
        assert_eq!(sel.pool(10), 30);
        let two = Selection { turn_cap: 2, ..sel };
        assert_eq!(select(&turns, 3, &two), vec![0, 1, 2]);
    }

    #[test]
    fn settings_are_validated() {
        assert!(Selection::default().validate().is_ok());
        assert!(
            Selection {
                pool_factor: 0,
                turn_cap: 1
            }
            .validate()
            .is_err()
        );
    }
}
