//! Incremental BPE training engine.
//!
//! This module is independent of text encoding and serialization. It accepts raw
//! bytes, learns numeric merge rules, and exposes the resulting vocabulary. Pair
//! occurrence sets and a max-heap ensure that each merge only updates neighboring
//! pairs instead of rescanning the corpus.
//!
//! ```rust
//! use feste::tokenizer::IncrementalBPE;
//!
//! let mut engine = IncrementalBPE::new();
//! let stats = engine.train(b"hello hello world", 20);
//! assert!(stats.merges_learned > 0);
//! assert_eq!(engine.vocab_size(), 256 + stats.merges_learned);
//! ```

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

/// A pair of token IDs.
pub type Pair = (usize, usize);

/// A compiled merge rule: `(left, right) -> result`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Merge {
    pub left: usize,
    pub right: usize,
    pub result: usize,
}

impl Merge {
    pub fn pair(self) -> Pair {
        (self.left, self.right)
    }
}

/// Summary of one training run.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TrainStats {
    pub merges_learned: usize,
    pub final_tokens: usize,
}

/// Progress information emitted after a merge has been applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MergeProgress {
    /// Zero-based merge index.
    pub merge_index: usize,
    pub total_merges: usize,
    pub pair: Pair,
    /// Number of non-overlapping occurrences merged in this step.
    pub count: usize,
    pub vocab_size: usize,
}

/// A reusable incremental BPE trainer.
///
/// Each call to [`train`](Self::train) or
/// [`train_with_progress`](Self::train_with_progress) starts from the 256 byte
/// tokens. The engine never writes to stdout; progress can be observed through a
/// callback.
#[derive(Clone, Debug)]
pub struct IncrementalBPE {
    vocab: HashMap<String, usize>,
    id_to_token: Vec<String>,
    merges: Vec<Merge>,
}

impl Default for IncrementalBPE {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalBPE {
    /// Create an engine containing the 256 base byte tokens.
    pub fn new() -> Self {
        let mut vocab = HashMap::with_capacity(256);
        let mut id_to_token = Vec::with_capacity(256);
        for byte in 0u8..=255 {
            let token = format!("<{:02x}>", byte);
            vocab.insert(token.clone(), byte as usize);
            id_to_token.push(token);
        }
        Self {
            vocab,
            id_to_token,
            merges: Vec::new(),
        }
    }

    /// Rebuild an engine from its validated serialized parts.
    pub(crate) fn from_parts(
        vocab: HashMap<String, usize>,
        id_to_token: Vec<String>,
        merges: Vec<Merge>,
    ) -> Self {
        Self {
            vocab,
            id_to_token,
            merges,
        }
    }

    pub fn vocab(&self) -> &HashMap<String, usize> {
        &self.vocab
    }

    pub fn id_to_token(&self) -> &[String] {
        &self.id_to_token
    }

    pub fn merges(&self) -> &[Merge] {
        &self.merges
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Learn up to `num_merges` rules from raw bytes.
    pub fn train(&mut self, bytes: &[u8], num_merges: usize) -> TrainStats {
        self.train_with_progress(bytes, num_merges, |_, _| {})
    }

    /// Train while observing the engine after every merge.
    ///
    /// The callback receives the updated engine, so callers can inspect token
    /// strings without cloning them. Ties are resolved by count descending and
    /// then token bytes lexicographically ascending, matching the original
    /// tokenizer's deterministic behavior.
    pub fn train_with_progress<F>(
        &mut self,
        bytes: &[u8],
        num_merges: usize,
        mut on_progress: F,
    ) -> TrainStats
    where
        F: FnMut(&Self, MergeProgress),
    {
        *self = Self::new();
        // 1. get the tokens as a vector of u8s
        let mut tokens: Vec<usize> = bytes.iter().map(|&byte| byte as usize).collect();
        // 2. transform the tokens into a vector of vectors of u8s
        let token_bytes: Rc<RefCell<Vec<Vec<u8>>>> =
            Rc::new(RefCell::new((0u8..=255).map(|byte| vec![byte]).collect()));
        let len: usize = tokens.len();
        // 3. initialize the previous and next vectors
        let mut previous: Vec<isize> = (0..len).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..len)
            .map(|i| if i + 1 < len { (i + 1) as isize } else { -1 })
            .collect();
        // record the number of tokens after merging
        let mut final_tokens = len;
        // 4. build a hashmap of pairs to their occurrences
        let mut occurrences: HashMap<Pair, BTreeSet<usize>> = HashMap::new();
        for position in 0..len.saturating_sub(1) {
            occurrences
                .entry((tokens[position], tokens[position + 1]))
                .or_default()
                .insert(position);
        }
        // 5. build a max-heap of pairs by occurrence count (the length of BTreeSet)
        let mut heap = PairHeap::new(Rc::clone(&token_bytes));
        for (&pair, positions) in &occurrences {
            heap.push(HeapEntry {
                pair,
                count: positions.len(),
            });
        }
        // 6. the loop of merging pairs
        'training: for merge_index in 0..num_merges {
            // 7. Heap entries are updated lazily; discard stale counts.
            let best = loop {
                let Some(entry) = heap.pop() else {
                    break 'training;
                };
                if occurrences.get(&entry.pair).map_or(0, BTreeSet::len) == entry.count {
                    break entry;
                }
            };

            // 8. Remove the selected pair before mutating the linked list. Remaining
            // positions are checked lazily because overlapping occurrences vanish.
            let positions = occurrences.remove(&best.pair).unwrap();
            // 9. create a new token by concatenating the two tokens
            let (left_token, right_token) = best.pair;
            let result = self.vocab.len();
            let merged_token = format!(
                "{}{}",
                self.id_to_token[left_token], self.id_to_token[right_token]
            );
            self.vocab.insert(merged_token.clone(), result);
            self.id_to_token.push(merged_token);
            // 10. add the new token to the token bytes
            let merged_bytes = {
                let bytes = token_bytes.borrow();
                bytes[left_token]
                    .iter()
                    .chain(&bytes[right_token])
                    .copied()
                    .collect::<Vec<_>>()
            };
            token_bytes.borrow_mut().push(merged_bytes);
            // 11. record the rule of merge.
            self.merges.push(Merge {
                left: left_token,
                right: right_token,
                result,
            });

            // 12. Ascending positions preserve left-to-right, non-overlapping merges.
            for position in positions {
                if tokens[position] != left_token {
                    continue;
                }
                let right = next[position];
                if right < 0 || tokens[right as usize] != right_token {
                    continue;
                }
                let right = right as usize;
                let left = previous[position];
                let after = next[right];
                // 13. remove the pair from the occurrences hashmap
                if left >= 0 {
                    remove_occurrence(
                        &mut occurrences,
                        (tokens[left as usize], left_token),
                        left as usize,
                    );
                }
                if after >= 0 {
                    remove_occurrence(
                        &mut occurrences,
                        (right_token, tokens[after as usize]),
                        right,
                    );
                }
                // 14. merge the list nodes
                tokens[position] = result;
                next[position] = after;
                previous[right] = -2;
                next[right] = -2;
                if after >= 0 {
                    previous[after as usize] = position as isize;
                }
                // 15. add the new pair to the occurrences hashmap
                if left >= 0 {
                    add_occurrence(
                        &mut occurrences,
                        &mut heap,
                        (tokens[left as usize], result),
                        left as usize,
                    );
                }
                if after >= 0 {
                    add_occurrence(
                        &mut occurrences,
                        &mut heap,
                        (result, tokens[after as usize]),
                        position,
                    );
                }
                // 16. update the number of tokens after merging
                final_tokens -= 1;
            }
            // 17. emit progress event
            on_progress(
                self,
                MergeProgress {
                    merge_index,
                    total_merges: num_merges,
                    pair: best.pair,
                    count: best.count,
                    vocab_size: self.vocab.len(),
                },
            );
        }

        TrainStats {
            merges_learned: self.merges.len(),
            final_tokens,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    pair: Pair,
    count: usize,
}

/// Max-heap with deterministic BPE tie-breaking. It borrows token bytes instead
/// of cloning strings into every heap entry.
struct PairHeap {
    entries: Vec<HeapEntry>,
    token_bytes: Rc<RefCell<Vec<Vec<u8>>>>,
}

impl PairHeap {
    fn new(token_bytes: Rc<RefCell<Vec<Vec<u8>>>>) -> Self {
        Self {
            entries: Vec::new(),
            token_bytes,
        }
    }

    fn compare(&self, a: &HeapEntry, b: &HeapEntry) -> Ordering {
        let bytes = self.token_bytes.borrow();
        a.count.cmp(&b.count).then_with(|| {
            bytes[b.pair.0]
                .cmp(&bytes[a.pair.0])
                .then_with(|| bytes[b.pair.1].cmp(&bytes[a.pair.1]))
        })
    }

    fn push(&mut self, entry: HeapEntry) {
        self.entries.push(entry);
        let mut index = self.entries.len() - 1;
        while index > 0 {
            let parent = (index - 1) / 2;
            if self.compare(&self.entries[parent], &self.entries[index]) != Ordering::Less {
                break;
            }
            self.entries.swap(parent, index);
            index = parent;
        }
    }

    fn pop(&mut self) -> Option<HeapEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let result = self.entries[0];
        let last = self.entries.pop().unwrap();
        if !self.entries.is_empty() {
            self.entries[0] = last;
            let mut index = 0;
            loop {
                let left = index * 2 + 1;
                if left >= self.entries.len() {
                    break;
                }
                let right = left + 1;
                let best = if right < self.entries.len()
                    && self.compare(&self.entries[left], &self.entries[right]) == Ordering::Less
                {
                    right
                } else {
                    left
                };
                if self.compare(&self.entries[index], &self.entries[best]) != Ordering::Less {
                    break;
                }
                self.entries.swap(index, best);
                index = best;
            }
        }
        Some(result)
    }
}

fn add_occurrence(
    occurrences: &mut HashMap<Pair, BTreeSet<usize>>,
    heap: &mut PairHeap,
    pair: Pair,
    position: usize,
) {
    let positions = occurrences.entry(pair).or_default();
    positions.insert(position);
    heap.push(HeapEntry {
        pair,
        count: positions.len(),
    });
}

pub(crate) fn remove_occurrence(
    occurrences: &mut HashMap<Pair, BTreeSet<usize>>,
    pair: Pair,
    position: usize,
) {
    if let Entry::Occupied(mut entry) = occurrences.entry(pair) {
        entry.get_mut().remove(&position);
        if entry.get().is_empty() {
            entry.remove();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_trains_without_stdout_and_reports_progress() {
        let mut engine = IncrementalBPE::new();
        let mut progress = Vec::new();
        let stats = engine.train_with_progress(b"hello hello", 20, |engine, event| {
            assert_eq!(event.vocab_size, engine.vocab_size());
            progress.push(event);
        });
        assert_eq!(stats.merges_learned, engine.merges().len());
        assert_eq!(progress.len(), stats.merges_learned);
        assert!(stats.final_tokens < b"hello hello".len());
        assert_eq!(engine.vocab_size(), 256 + stats.merges_learned);
    }

    #[test]
    fn training_resets_previous_rules() {
        let mut engine = IncrementalBPE::new();
        engine.train(b"hello hello", 20);
        let stats = engine.train(b"xyz xyz", 20);
        assert_eq!(stats.merges_learned, engine.merges().len());
        assert_eq!(engine.vocab_size(), 256 + stats.merges_learned);
    }

    #[test]
    fn empty_input_produces_no_merges() {
        let mut engine = IncrementalBPE::new();
        let stats = engine.train(b"", 100);
        assert_eq!(stats, TrainStats::default());
        assert_eq!(engine.vocab_size(), 256);
    }
}
