//! Choosing a token from a row's logits: temperature and nucleus (top-p) sampling.
//!
//! The random part of a choice is one number in `[0, 1)` that the scheduler derives from the
//! request's seed and the token's position ([`RowSampling::draw`]). The same request therefore
//! gets the same tokens whatever else shares its batches, and however many of its tokens are
//! computed per batch.
//!
//! A [`Sampler`] owns two vocabulary-sized buffers made once; sampling allocates nothing.

use crate::scheduler::RowSampling;
use std::cmp::Ordering;

pub struct Sampler {
    /// `exp((logit - max) / temperature)` per token: probabilities times an unknown constant.
    weights: Vec<f32>,
    /// Token ids, partly sorted by weight.
    order: Vec<u32>,
}

impl Sampler {
    pub fn new(vocab: usize) -> Sampler {
        Sampler {
            weights: vec![0.0; vocab],
            order: (0..vocab as u32).collect(),
        }
    }

    /// The token of highest logit; of several, the one of lowest id.
    pub fn greedy(logits: &[f32]) -> u32 {
        let mut best = 0;
        for (id, &logit) in logits.iter().enumerate() {
            if logit > logits[best] {
                best = id;
            }
        }
        best as u32
    }

    /// Chooses a token. `logits` must have the length this sampler was made for.
    ///
    /// With `temperature` 0 this is [`greedy`](Self::greedy). Otherwise the logits are divided
    /// by the temperature and turned into probabilities; with `top_p` below 1 only the most
    /// probable tokens whose probabilities add up to at least `top_p` remain; and `draw` picks
    /// among what remains in proportion to probability.
    pub fn sample(&mut self, logits: &[f32], how: RowSampling) -> u32 {
        let best = Self::greedy(logits);
        if how.temperature <= 0.0 || logits.len() != self.weights.len() {
            return best;
        }
        let max = logits[best as usize];
        let mut total = 0.0f64;
        for (weight, &logit) in self.weights.iter_mut().zip(logits) {
            *weight = ((logit - max) / how.temperature).exp();
            total += f64::from(*weight);
        }
        // A logit that is not a number leaves nothing to sample from.
        if !total.is_finite() || total <= 0.0 {
            return best;
        }
        let draw = f64::from(how.draw.clamp(0.0, 1.0));

        if how.top_p >= 1.0 {
            let target = draw * total;
            let mut sum = 0.0f64;
            for (id, &weight) in self.weights.iter().enumerate() {
                sum += f64::from(weight);
                if sum > target {
                    return id as u32;
                }
            }
            return best;
        }

        // The nucleus: the heaviest tokens, until their weights reach `top_p` of the total.
        // It is usually a handful of tokens, so only the heaviest `k` are sorted, and `k` grows
        // if that was not enough.
        let weights = &self.weights;
        let heavier_first = |a: &u32, b: &u32| -> Ordering {
            weights[*b as usize]
                .total_cmp(&weights[*a as usize])
                .then(a.cmp(b))
        };
        let vocab = self.order.len();
        let needed = f64::from(how.top_p) * total;
        let mut k = 64.min(vocab);
        let (nucleus, mass) = loop {
            if k < vocab {
                self.order.select_nth_unstable_by(k - 1, heavier_first);
            }
            self.order[..k].sort_unstable_by(heavier_first);
            let mut sum = 0.0f64;
            let mut reached = None;
            for (n, &id) in self.order[..k].iter().enumerate() {
                sum += f64::from(weights[id as usize]);
                if sum >= needed {
                    reached = Some(n + 1);
                    break;
                }
            }
            match reached {
                Some(n) => break (n, sum),
                None if k == vocab => break (vocab, sum),
                None => k = (k * 4).min(vocab),
            }
        };
        let target = draw * mass;
        let mut sum = 0.0f64;
        for &id in &self.order[..nucleus] {
            sum += f64::from(weights[id as usize]);
            if sum > target {
                return id;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::draw;

    fn how(temperature: f32, top_p: f32, draw: f32) -> RowSampling {
        RowSampling {
            temperature,
            top_p,
            draw,
        }
    }

    /// Logits whose softmax is `probabilities`.
    fn logits_for(probabilities: &[f32]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln() + 3.0).collect()
    }

    #[test]
    fn greedy_takes_the_highest_logit_and_the_lowest_id_among_equals() {
        assert_eq!(Sampler::greedy(&[0.1, 2.0, -1.0, 2.0]), 1);
        assert_eq!(Sampler::greedy(&[-5.0]), 0);
        let mut sampler = Sampler::new(4);
        for d in [0.0, 0.5, 0.999] {
            assert_eq!(sampler.sample(&[0.1, 2.0, -1.0, 2.0], how(0.0, 1.0, d)), 1);
        }
    }

    #[test]
    fn tokens_are_drawn_in_proportion_to_their_probability() {
        let probabilities = [0.5, 0.25, 0.125, 0.0625, 0.0625];
        let logits = logits_for(&probabilities);
        let mut sampler = Sampler::new(5);
        let mut counts = [0u32; 5];
        let n = 40_000;
        for position in 0..n {
            let token = sampler.sample(&logits, how(1.0, 1.0, draw(7, position)));
            counts[token as usize] += 1;
        }
        for (count, p) in counts.iter().zip(probabilities) {
            let got = *count as f32 / n as f32;
            assert!((got - p).abs() < 0.01, "{counts:?}");
        }
    }

    #[test]
    fn the_draw_walks_the_tokens_in_order() {
        let logits = logits_for(&[0.5, 0.25, 0.25]);
        let mut sampler = Sampler::new(3);
        let mut pick = |d: f32| sampler.sample(&logits, how(1.0, 1.0, d));
        assert_eq!(pick(0.0), 0);
        assert_eq!(pick(0.49), 0);
        assert_eq!(pick(0.51), 1);
        assert_eq!(pick(0.74), 1);
        assert_eq!(pick(0.76), 2);
        assert_eq!(pick(0.999_999), 2);
    }

    #[test]
    fn temperature_sharpens_and_flattens() {
        // Probabilities 0.6 and 0.4; at temperature 0.25 they become 0.835 and 0.165, at 4 they
        // become 0.525 and 0.475.
        let logits = logits_for(&[0.6, 0.4]);
        let mut sampler = Sampler::new(2);
        let mut share_of_first = |temperature: f32| {
            let n = 20_000;
            let first = (0..n)
                .filter(|&p| sampler.sample(&logits, how(temperature, 1.0, draw(3, p))) == 0)
                .count();
            first as f32 / n as f32
        };
        assert!((share_of_first(1.0) - 0.6).abs() < 0.015);
        assert!((share_of_first(0.25) - 0.835).abs() < 0.015);
        assert!((share_of_first(4.0) - 0.525).abs() < 0.015);
    }

    #[test]
    fn top_p_keeps_only_the_nucleus() {
        // Sorted by probability: token 3 (0.4), 0 (0.3), 4 (0.2), 1 (0.06), 2 (0.04).
        let logits = logits_for(&[0.3, 0.06, 0.04, 0.4, 0.2]);
        let mut sampler = Sampler::new(5);
        let mut seen = |top_p: f32| {
            let mut counts = [0u32; 5];
            for position in 0..20_000 {
                let token = sampler.sample(&logits, how(1.0, top_p, draw(9, position)));
                counts[token as usize] += 1;
            }
            counts
        };
        // 0.4 alone reaches 0.35.
        let c = seen(0.35);
        assert_eq!((c[0], c[1], c[2], c[4]), (0, 0, 0, 0), "{c:?}");
        // 0.4 + 0.3 reaches 0.7; within the nucleus the shares are 4/7 and 3/7.
        let c = seen(0.7);
        assert_eq!((c[1], c[2], c[4]), (0, 0, 0), "{c:?}");
        assert!((c[3] as f32 / 20_000.0 - 4.0 / 7.0).abs() < 0.015, "{c:?}");
        // 0.9 needs the three heaviest.
        let c = seen(0.9);
        assert_eq!((c[1], c[2]), (0, 0), "{c:?}");
        assert!(c[0] > 0 && c[3] > 0 && c[4] > 0, "{c:?}");
        // The first draw of a nucleus is its heaviest token.
        assert_eq!(sampler.sample(&logits, how(1.0, 0.9, 0.0)), 3);
    }

    /// A nucleus wider than the first 64 candidates is found by widening the search, and equals
    /// what sorting the whole vocabulary gives.
    #[test]
    fn a_wide_nucleus_matches_a_full_sort() {
        let vocab = 1000;
        let logits: Vec<f32> = (0..vocab)
            .map(|i| draw(21, i as u64) * 2.0 + if i % 7 == 0 { 0.5 } else { 0.0 })
            .collect();
        let mut sampler = Sampler::new(vocab);
        for (top_p, position) in [(0.5f32, 1u64), (0.9, 2), (0.99, 3), (0.999_9, 4), (0.2, 5)] {
            let d = draw(5, position);
            // The same choice, the slow way.
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let weights: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
            let mut order: Vec<u32> = (0..vocab as u32).collect();
            order.sort_by(|&a, &b| {
                weights[b as usize]
                    .total_cmp(&weights[a as usize])
                    .then(a.cmp(&b))
            });
            let mut sum = 0.0f64;
            let mut nucleus = vocab;
            for (n, &id) in order.iter().enumerate() {
                sum += f64::from(weights[id as usize]);
                if sum >= f64::from(top_p) * total {
                    nucleus = n + 1;
                    break;
                }
            }
            assert!(top_p < 0.3 || nucleus > 64, "the case is meant to be wide");
            let target = f64::from(d) * sum;
            let mut walk = 0.0f64;
            let mut want = None;
            for &id in &order[..nucleus] {
                walk += f64::from(weights[id as usize]);
                if walk > target {
                    want = Some(id);
                    break;
                }
            }
            assert_eq!(
                Some(sampler.sample(&logits, how(1.0, top_p, d))),
                want,
                "top_p {top_p}"
            );
        }
    }

    #[test]
    fn logits_that_are_not_numbers_fall_back_to_the_greedy_choice() {
        let mut sampler = Sampler::new(3);
        let token = sampler.sample(&[1.0, f32::NAN, 2.0], how(1.0, 0.9, 0.5));
        assert_eq!(token, 2);
        // A sampler made for another vocabulary does not read out of bounds.
        assert_eq!(sampler.sample(&[1.0, 5.0], how(1.0, 0.9, 0.5)), 1);
    }
}
