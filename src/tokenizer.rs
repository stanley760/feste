//! Byte Pair Encoding (BPE) Tokenizer
//!
//! This module implements BPE tokenization from scratch. BPE is the standard
//! tokenization method used by GPT-2, GPT-3, and many other language models.
//!
//! ## How BPE Works
//!
//! 1. **Start with byte-level encoding**: 256 base tokens (one per byte value: 0-255)
//! 2. **Count adjacent pairs**: Find the most common adjacent token pair in the corpus
//! 3. **Merge the most frequent pair**: Create a new token representing that pair
//! 4. **Repeat**: Continue until vocabulary reaches the target size
//!
//! ## Implementation Notes
//!
//! Tokens are represented internally by numeric IDs. Training maintains pair
//! occurrence sets and a max-heap so that each merge only updates neighboring
//! pairs instead of rescanning and recounting the entire corpus. Encoding keeps
//! the original rank-pass semantics, but uses pair position indexes to visit
//! only matching occurrences instead of scanning the whole text for every rule.
//!
//! Encoding intentionally processes the whole input in order. With rank-pass
//! merge semantics, repetitive text can have token boundaries that depend on the
//! phase of the entire run, so independent chunks cannot guarantee identical output.
//!
//! The serialized JSON format remains compatible with earlier versions: it stores
//! the string vocabulary and string merge pairs, while all lookup tables are
//! rebuilt when a tokenizer is loaded.

pub mod decode;
pub mod incremental;

pub use decode::{parse_token, TokenDecoder};
use incremental::remove_occurrence;
pub use incremental::{IncrementalBPE, Merge, MergeProgress, Pair, TrainStats};

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

/// A Byte Pair Encoding tokenizer
///
/// The tokenizer combines a reusable incremental training engine with a cached
/// byte decoder. Merge rules are applied by rank during encoding.
#[derive(Clone, Serialize, Deserialize)]
#[serde(from = "TokenizerData", into = "TokenizerData")]
pub struct BPETokenizer {
    engine: IncrementalBPE,
    decoder: TokenDecoder,

    /// Unknown token (currently unused, kept for API/serialization compatibility).
    #[allow(dead_code)]
    unk_token: String,
}

/// The original, stable JSON representation.
#[derive(Serialize, Deserialize)]
struct TokenizerData {
    vocab: HashMap<String, usize>,
    merges: Vec<(String, String)>,
    #[serde(default)]
    unk_token: String,
}

impl From<&BPETokenizer> for TokenizerData {
    fn from(tokenizer: &BPETokenizer) -> Self {
        Self {
            vocab: tokenizer.engine.vocab().clone(),
            merges: tokenizer
                .engine
                .merges()
                .iter()
                .map(|merge| {
                    (
                        tokenizer.engine.id_to_token()[merge.left].clone(),
                        tokenizer.engine.id_to_token()[merge.right].clone(),
                    )
                })
                .collect(),
            unk_token: tokenizer.unk_token.clone(),
        }
    }
}

impl From<BPETokenizer> for TokenizerData {
    fn from(tokenizer: BPETokenizer) -> Self {
        Self::from(&tokenizer)
    }
}

impl From<TokenizerData> for BPETokenizer {
    fn from(data: TokenizerData) -> Self {
        let mut id_to_token = vec![String::new(); data.vocab.len()];
        let mut seen_ids = vec![false; data.vocab.len()];
        for (token, id) in data.vocab {
            if id >= id_to_token.len() || seen_ids[id] {
                // Direct serde conversion cannot return a detailed error. The
                // normal save/load paths use valid data produced by this type.
                return Self::new(256);
            }
            seen_ids[id] = true;
            id_to_token[id] = token;
        }

        let vocab: HashMap<String, usize> = id_to_token
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id))
            .collect();
        let mut merges = Vec::with_capacity(data.merges.len());
        let mut used_results = vec![false; id_to_token.len()];

        for (left, right) in data.merges {
            let (Some(&left_id), Some(&right_id)) = (vocab.get(&left), vocab.get(&right)) else {
                return Self::new(256);
            };
            let Some(&result) = vocab.get(&format!("{}{}", left, right)) else {
                return Self::new(256);
            };
            // A merge may only depend on tokens created by earlier rules.
            if result <= left_id || result <= right_id || used_results[result] {
                return Self::new(256);
            }
            used_results[result] = true;
            merges.push(Merge {
                left: left_id,
                right: right_id,
                result,
            });
        }

        let engine = IncrementalBPE::from_parts(vocab, id_to_token, merges);
        let decoder = TokenDecoder::from_tokens(engine.id_to_token());
        Self {
            engine,
            decoder,
            unk_token: data.unk_token,
        }
    }
}

impl BPETokenizer {
    /// Create a new tokenizer with base vocabulary
    ///
    /// Initializes the tokenizer with 256 base tokens representing each possible
    /// byte value (0-255). These are encoded as hex strings like "<00>", "<01>", etc.
    /// The target vocabulary size is applied by [`Self::train`].
    pub fn new(_vocab_size: usize) -> Self {
        let engine = IncrementalBPE::new();
        let decoder = TokenDecoder::from_tokens(engine.id_to_token());
        Self {
            engine,
            decoder,
            unk_token: "<unk>".to_string(),
        }
    }

    /// Train BPE on a text corpus
    ///
    /// Each call starts a fresh tokenizer. For vocabularies above 2256 tokens,
    /// training uses a UTF-8-safe prefix sample of at most 200KB. Pair counts are
    /// updated incrementally after each merge rather than recomputed.
    pub fn train(&mut self, text: &str, vocab_size: usize) {
        *self = Self::new(vocab_size);
        if vocab_size <= 256 {
            return;
        }
        let num_merges = vocab_size - 256;

        println!("Training BPE tokenizer...");
        println!("  Starting vocab size: {}", self.engine.vocab_size());
        println!("  Target vocab size: {}", vocab_size);
        println!("  Corpus size: {} bytes", text.len());

        const SAMPLE_SIZE: usize = 200_000;
        let training_text = if num_merges > 2000 && text.len() > SAMPLE_SIZE {
            let mut sample_size = SAMPLE_SIZE;
            while !text.is_char_boundary(sample_size) {
                sample_size -= 1;
            }
            println!(
                "  Using {}KB UTF-8-safe training sample for speed",
                sample_size / 1000
            );
            &text[..sample_size]
        } else {
            text
        };

        let mut engine = IncrementalBPE::new();
        let stats =
            engine.train_with_progress(training_text.as_bytes(), num_merges, |engine, progress| {
                if progress.merge_index % 50 == 0 {
                    println!(
                        "  Merge {}/{}: ({:?}, {:?}) (count: {}) -> vocab size: {}",
                        progress.merge_index + 1,
                        progress.total_merges,
                        engine.id_to_token()[progress.pair.0],
                        engine.id_to_token()[progress.pair.1],
                        progress.count,
                        progress.vocab_size
                    );
                }
            });
        self.decoder = TokenDecoder::from_tokens(engine.id_to_token());
        self.engine = engine;

        println!(
            "Training complete! Final vocab size: {}",
            self.engine.vocab_size()
        );
        println!(
            "Learned {} merges ({} tokens remain)\n",
            stats.merges_learned, stats.final_tokens
        );
    }

    /// Encode text to token IDs.
    ///
    /// Pair occurrence sets avoid rescanning text for rules that are absent or rare.
    /// The whole input is processed in order to preserve rank-pass merge semantics.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_ids(text)
    }

    /// Encode in merge-rank passes using numeric token IDs.
    fn encode_ids(&self, text: &str) -> Vec<usize> {
        let mut tokens: Vec<usize> = text.bytes().map(|byte| byte as usize).collect();
        let len = tokens.len();
        if len == 0 || self.engine.merges().is_empty() {
            return tokens;
        }

        let mut previous: Vec<isize> = (0..len).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..len)
            .map(|i| if i + 1 < len { (i + 1) as isize } else { -1 })
            .collect();
        let mut occurrences: HashMap<Pair, BTreeSet<usize>> = HashMap::new();
        for position in 0..len.saturating_sub(1) {
            occurrences
                .entry((tokens[position], tokens[position + 1]))
                .or_default()
                .insert(position);
        }

        // Preserve the original encoder's behavior: each rank is applied once,
        // in ascending order. Earlier-rank pairs created by a later merge are
        // intentionally not revisited during this call.
        for merge in self.engine.merges() {
            let Some(positions) = occurrences.remove(&merge.pair()) else {
                continue;
            };
            for position in positions {
                if tokens[position] != merge.left {
                    continue;
                }
                let right = next[position];
                if right < 0 || tokens[right as usize] != merge.right {
                    continue;
                }
                let right = right as usize;
                let left = previous[position];
                let after = next[right];
                if left >= 0 {
                    remove_occurrence(
                        &mut occurrences,
                        (tokens[left as usize], merge.left),
                        left as usize,
                    );
                }
                if after >= 0 {
                    remove_occurrence(
                        &mut occurrences,
                        (merge.right, tokens[after as usize]),
                        right,
                    );
                }

                tokens[position] = merge.result;
                next[position] = after;
                previous[right] = -2;
                next[right] = -2;
                if after >= 0 {
                    previous[after as usize] = position as isize;
                }
                if left >= 0 {
                    occurrences
                        .entry((tokens[left as usize], merge.result))
                        .or_default()
                        .insert(left as usize);
                }
                if after >= 0 {
                    occurrences
                        .entry((merge.result, tokens[after as usize]))
                        .or_default()
                        .insert(position);
                }
            }
        }

        let mut ids = Vec::new();
        let mut position = 0isize;
        while position >= 0 {
            let index = position as usize;
            ids.push(tokens[index]);
            position = next[index];
        }
        ids
    }

    /// Decode token IDs back to text using cached ID-to-token lookups.
    pub fn decode(&self, ids: &[usize]) -> String {
        self.decoder.decode(ids)
    }

    /// Get the vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }

    /// Save tokenizer to a JSON file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load tokenizer from a JSON file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = fs::read_to_string(path)?;
        let tokenizer: BPETokenizer = serde_json::from_str(&json)?;
        Ok(tokenizer)
    }

    /// Get statistics about the tokenizer.
    pub fn stats(&self) -> TokenizerStats {
        TokenizerStats {
            vocab_size: self.engine.vocab_size(),
            num_merges: self.engine.merges().len(),
            base_tokens: 256,
        }
    }

    /// Analyze vocabulary and display insights.
    pub fn analyze_vocabulary(&self, sample_text: &str) {
        println!("\n=== Vocabulary Analysis ===\n");

        let mut readable_tokens: Vec<(String, usize)> = self
            .engine
            .vocab()
            .iter()
            .filter(|(token, _)| !token.starts_with('<') || token.len() > 4)
            .map(|(token, id)| (token.clone(), *id))
            .collect();
        readable_tokens.sort_by_key(|(_, id)| *id);

        println!("Token Composition:");
        println!("  Base tokens (bytes): 256");
        println!("  Learned merges: {}", self.engine.merges().len());
        println!("  Total vocabulary: {}\n", self.engine.vocab_size());

        println!("Sample of Learned Tokens (first 30):");
        for (token, id) in readable_tokens.iter().take(30) {
            let decoded = TokenDecoder::decode_token(token);
            if decoded.len() <= 20 && !decoded.is_empty() {
                println!("  [{}] \"{}\"", id, decoded);
            }
        }

        if !sample_text.is_empty() {
            let sample_chars: String = sample_text.chars().take(10000).collect();
            let tokens = self.encode(&sample_chars);
            let char_count = sample_chars.chars().count();
            let token_count = tokens.len();
            println!("\nCompression Analysis (on sample):");
            println!("  Sample size: {} characters", char_count);
            println!("  Token count: {} tokens", token_count);
            if token_count > 0 {
                let compression_ratio = char_count as f64 / token_count as f64;
                println!("  Compression ratio: {:.2}x", compression_ratio);
                println!("  Avg chars per token: {:.1}", compression_ratio);
            }
        }

        println!("\nExample Tokenizations:");
        for example in [
            "To be, or not to be",
            "Romeo and Juliet",
            "Wherefore art thou",
            "The quality of mercy",
        ] {
            let tokens = self.encode(example);
            let token_strs: Vec<String> = tokens
                .iter()
                .map(|&id| {
                    String::from_utf8_lossy(self.decoder.token_bytes(id).unwrap_or_default())
                        .into_owned()
                })
                .collect();
            println!(
                "  \"{}\" -> {} tokens: [{}]",
                example,
                tokens.len(),
                token_strs.join("|")
            );
        }
        println!("\n{}\n", "=".repeat(60));
    }

    /// Parse a concatenation of hexadecimal token strings into bytes.
    #[cfg(test)]
    fn decode_token(&self, token: &str) -> String {
        TokenDecoder::decode_token(token)
    }
}

/// Statistics about a tokenizer's vocabulary.
#[derive(Debug)]
pub struct TokenizerStats {
    /// Total vocabulary size (256 + number of merges).
    pub vocab_size: usize,
    /// Number of merge rules learned.
    pub num_merges: usize,
    /// Number of base tokens (always 256 for byte-level BPE).
    pub base_tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn naive_train(
        text: &str,
        vocab_size: usize,
    ) -> (HashMap<String, usize>, Vec<(String, String)>) {
        let mut vocab: HashMap<String, usize> = (0u8..=255)
            .map(|byte| (format!("<{:02x}>", byte), byte as usize))
            .collect();
        let mut tokens: Vec<String> = text.bytes().map(|byte| format!("<{:02x}>", byte)).collect();
        let mut merges = Vec::new();
        for _ in 256..vocab_size {
            let mut counts = HashMap::new();
            for window in tokens.windows(2) {
                *counts
                    .entry((window[0].clone(), window[1].clone()))
                    .or_insert(0) += 1;
            }
            let Some(((left, right), _)) = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            else {
                break;
            };
            let merged = format!("{}{}", left, right);
            vocab.insert(merged.clone(), vocab.len());
            merges.push((left.clone(), right.clone()));
            let mut output = Vec::with_capacity(tokens.len());
            let mut index = 0;
            while index < tokens.len() {
                if index + 1 < tokens.len() && tokens[index] == left && tokens[index + 1] == right {
                    output.push(merged.clone());
                    index += 2;
                } else {
                    output.push(tokens[index].clone());
                    index += 1;
                }
            }
            tokens = output;
        }
        (vocab, merges)
    }

    fn naive_encode(
        vocab: &HashMap<String, usize>,
        merges: &[(String, String)],
        text: &str,
    ) -> Vec<usize> {
        let mut tokens: Vec<String> = text.bytes().map(|byte| format!("<{:02x}>", byte)).collect();
        for (left, right) in merges {
            let merged = format!("{}{}", left, right);
            let mut output = Vec::with_capacity(tokens.len());
            let mut index = 0;
            while index < tokens.len() {
                if index + 1 < tokens.len() && &tokens[index] == left && &tokens[index + 1] == right
                {
                    output.push(merged.clone());
                    index += 2;
                } else {
                    output.push(tokens[index].clone());
                    index += 1;
                }
            }
            tokens = output;
        }
        tokens.iter().map(|token| vocab[token]).collect()
    }

    #[test]
    fn test_decode_token_single_byte() {
        assert_eq!(BPETokenizer::new(256).decode_token("<68>"), "h");
    }

    #[test]
    fn test_decode_token_multiple_bytes() {
        assert_eq!(
            BPETokenizer::new(256).decode_token("<68><65><6c><6c><6f>"),
            "hello"
        );
    }

    #[test]
    fn test_decode_token_with_space() {
        assert_eq!(BPETokenizer::new(256).decode_token("<68><69><20>"), "hi ");
    }

    #[test]
    fn test_decode_token_utf8_multibyte() {
        assert_eq!(BPETokenizer::new(256).decode_token("<c3><a9>"), "é");
    }

    #[test]
    fn test_decode_token_empty() {
        assert_eq!(BPETokenizer::new(256).decode_token(""), "");
    }

    #[test]
    fn test_decode_basic() {
        let tokenizer = BPETokenizer::new(256);
        assert_eq!(tokenizer.decode(&tokenizer.encode("hello")), "hello");
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let tokenizer = BPETokenizer::new(256);
        for text in [
            "hello",
            "Hello, world!",
            "To be, or not to be",
            "123 456 789",
            "special chars: !@#$%^&*()",
            "newline\nand\ttab",
            "UTF-8: café, naïve, 日本語 😀",
        ] {
            assert_eq!(tokenizer.decode(&tokenizer.encode(text)), text);
        }
    }

    #[test]
    fn test_encode_decode_with_merges() {
        let mut tokenizer = BPETokenizer::new(300);
        tokenizer.train("hello hello world world hello", 300);
        assert_eq!(
            tokenizer.decode(&tokenizer.encode("hello world")),
            "hello world"
        );
    }

    #[test]
    fn test_decode_token_concatenated() {
        assert_eq!(
            BPETokenizer::new(256).decode_token("<68><65><6c><6c><6f><20><77><6f><72><6c><64>"),
            "hello world"
        );
    }

    #[test]
    fn test_vocab_size() {
        let tokenizer = BPETokenizer::new(256);
        assert_eq!(tokenizer.vocab_size(), 256);
        let mut tokenizer = BPETokenizer::new(512);
        tokenizer.train("hello hello world", 512);
        assert!(tokenizer.vocab_size() > 256);
        assert!(tokenizer.vocab_size() <= 512);
        assert_eq!(
            tokenizer.engine.merges().len(),
            tokenizer.vocab_size() - 256
        );
    }

    #[test]
    fn test_base_vocab_coverage() {
        let tokenizer = BPETokenizer::new(256);
        for byte in 0u8..=255 {
            let text = String::from_utf8(vec![byte])
                .unwrap_or_else(|_| String::from_utf8_lossy(&[byte]).into_owned());
            assert_eq!(tokenizer.decode(&tokenizer.encode(&text)), text);
        }
    }

    #[test]
    fn test_training_sample_is_utf8_safe() {
        let mut tokenizer = BPETokenizer::new(2300);
        let text = format!("{}é{}", "a".repeat(199_999), "b".repeat(100));
        tokenizer.train(&text, 2300);
        assert_eq!(tokenizer.decode(&tokenizer.encode(&text)), text);
    }

    #[test]
    fn test_retraining_resets_vocabulary_and_merges() {
        let mut tokenizer = BPETokenizer::new(400);
        tokenizer.train(&"hello hello world ".repeat(100), 400);
        tokenizer.train("xyz xyz xyz", 300);
        let mut fresh = BPETokenizer::new(300);
        fresh.train("xyz xyz xyz", 300);
        assert_eq!(tokenizer.engine.vocab(), fresh.engine.vocab());
        assert_eq!(tokenizer.engine.merges(), fresh.engine.merges());
        assert!(tokenizer.vocab_size() <= 300);
        assert_eq!(
            tokenizer.engine.merges().len(),
            tokenizer.vocab_size() - 256
        );
    }

    #[test]
    fn test_incremental_training_matches_naive_reference() {
        let cases = [
            "aaaaa aaaaa ababab",
            "hello hello world world hello",
            "abracadabra abracadabra mississippi",
            "日本語 café café 日本語 😀😀",
            &"the quick brown fox jumps over the lazy dog ".repeat(20),
        ];
        for text in cases {
            let (expected_vocab, expected_merges) = naive_train(text, 340);
            let mut tokenizer = BPETokenizer::new(340);
            tokenizer.train(text, 340);
            assert_eq!(
                tokenizer.engine.vocab(),
                &expected_vocab,
                "vocabulary mismatch for {text:?}"
            );
            let actual_merges: Vec<(String, String)> = tokenizer
                .engine
                .merges()
                .iter()
                .map(|merge| {
                    (
                        tokenizer.engine.id_to_token()[merge.left].clone(),
                        tokenizer.engine.id_to_token()[merge.right].clone(),
                    )
                })
                .collect();
            assert_eq!(
                actual_merges, expected_merges,
                "merge mismatch for {text:?}"
            );
            for sample in [text, "a", "ababa", " unseen 日本語 😀"] {
                assert_eq!(
                    tokenizer.encode(sample),
                    naive_encode(&expected_vocab, &expected_merges, sample),
                    "encoding mismatch for {sample:?}"
                );
            }
        }
    }

    #[test]
    fn test_indexed_encoder_matches_naive_on_long_runs() {
        let pattern = "hello world café 日本語 😀\n";
        let mut tokenizer = BPETokenizer::new(512);
        tokenizer.train(&pattern.repeat(1000), 512);
        let merges: Vec<(String, String)> = tokenizer
            .engine
            .merges()
            .iter()
            .map(|merge| {
                (
                    tokenizer.engine.id_to_token()[merge.left].clone(),
                    tokenizer.engine.id_to_token()[merge.right].clone(),
                )
            })
            .collect();
        for text in [
            "a".repeat(1000),
            "b".repeat(1000),
            "b".repeat(100_000),
            format!("{}😀{}", "a".repeat(1000), "b".repeat(1000)),
            format!("{}😀{}", "a".repeat(100_000), "b".repeat(100_000)),
        ] {
            assert_eq!(
                tokenizer.encode(&text),
                naive_encode(tokenizer.engine.vocab(), &merges, &text)
            );
            assert_eq!(tokenizer.decode(&tokenizer.encode(&text)), text);
        }
    }

    #[test]
    fn test_large_input_roundtrip_across_former_chunk_boundaries() {
        let pattern = "hello world café 日本語 😀\n";
        let mut tokenizer = BPETokenizer::new(512);
        tokenizer.train(&pattern.repeat(1000), 512);
        let repetitive_text = pattern.repeat(20_000);
        let boundary_text = format!("{}😀{}", "a".repeat(99_999), "b".repeat(200_000));
        for text in [repetitive_text, boundary_text] {
            assert!(text.len() > 200_000);
            let ids = tokenizer.encode(&text);
            assert_eq!(tokenizer.decode(&ids), text);
        }
    }

    #[test]
    fn test_json_roundtrip_and_legacy_format() {
        let mut tokenizer = BPETokenizer::new(300);
        tokenizer.train("hi hi hello", 300);
        let value = serde_json::to_value(&tokenizer).unwrap();
        assert!(value.get("id_to_token").is_none());
        assert!(value.get("merge_ranks").is_none());
        let loaded: BPETokenizer = serde_json::from_value(value).unwrap();
        assert_eq!(loaded.engine.vocab(), tokenizer.engine.vocab());
        assert_eq!(loaded.engine.merges(), tokenizer.engine.merges());
        assert_eq!(loaded.encode("hi hi"), tokenizer.encode("hi hi"));

        // A minimal handcrafted legacy file, independent of the new writer.
        let mut legacy_vocab = serde_json::Map::new();
        for byte in 0u8..=255 {
            legacy_vocab.insert(format!("<{:02x}>", byte), serde_json::json!(byte));
        }
        legacy_vocab.insert("<68><69>".to_string(), serde_json::json!(256));
        let legacy = serde_json::json!({
            "vocab": legacy_vocab,
            "merges": [["<68>", "<69>"]],
            "unk_token": "<unk>"
        });
        let loaded: BPETokenizer = serde_json::from_value(legacy).unwrap();
        assert_eq!(loaded.encode("hi"), vec![256]);
        assert_eq!(loaded.decode(&[256]), "hi");
        assert_eq!(loaded.engine.id_to_token()[256], "<68><69>");
    }

    #[test]
    #[ignore = "manual release-mode performance check"]
    fn benchmark_tokenizer() {
        let words = [
            "The",
            "quick",
            "brown",
            "fox",
            "jumps",
            "over",
            "lazy",
            "dog",
            "language",
            "model",
            "token",
            "train",
            "rust",
            "memory",
            "system",
            "data",
            "hello",
            "world",
            "café",
            "日本語",
            "😀",
            "computer",
            "science",
            "learning",
            "pattern",
            "text",
        ];
        let mut state = 0x1234_5678u64;
        let mut text = String::with_capacity(2_640_000);
        for _ in 0..40_000 {
            for _ in 0..12 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                text.push_str(words[(state as usize) % words.len()]);
                text.push(' ');
            }
            text.push('\n');
        }
        let mut tokenizer = BPETokenizer::new(1024);
        let start = Instant::now();
        tokenizer.train(&text, 1024);
        let training = start.elapsed();

        let start = Instant::now();
        let ids = tokenizer.encode(&text);
        let encoding = start.elapsed();
        assert_eq!(tokenizer.decode(&ids), text);
        println!(
            "benchmark: {} bytes, {} merges, train={:?}, encode={:?}, {} tokens",
            text.len(),
            tokenizer.engine.merges().len(),
            training,
            encoding,
            ids.len()
        );
    }
}
