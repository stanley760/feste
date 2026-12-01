//! Cached decoding for hexadecimal byte tokens.
//!
//! Tokens use the canonical `<xx><yy>...` representation. [`TokenDecoder`] parses
//! each token once, then decoding a sequence of IDs only copies cached bytes.
//!
//! ```rust
//! use feste::tokenizer::TokenDecoder;
//!
//! let decoder = TokenDecoder::from(vec![
//!     "<68><65><6c><6c><6f>".to_string(),
//!     "<20><e6><97><a5><e6><9c><ac>".to_string(),
//! ]);
//! assert_eq!(decoder.decode(&[0, 1]), "hello 日本");
//! ```

/// A decoder that caches the raw bytes for every token ID.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TokenDecoder {
    token_bytes: Vec<Vec<u8>>,
}

impl TokenDecoder {
    /// Build a decoder from tokens indexed by ID.
    pub fn from_tokens(tokens: &[String]) -> Self {
        Self {
            token_bytes: tokens.iter().map(|token| parse_token(token)).collect(),
        }
    }

    /// Number of cached tokens.
    pub fn len(&self) -> usize {
        self.token_bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.token_bytes.is_empty()
    }

    /// Look up a token's cached raw bytes.
    pub fn token_bytes(&self, id: usize) -> Option<&[u8]> {
        self.token_bytes.get(id).map(Vec::as_slice)
    }

    /// Decode token IDs, silently skipping unknown IDs.
    pub fn decode(&self, ids: &[usize]) -> String {
        let capacity: usize = ids
            .iter()
            .filter_map(|&id| self.token_bytes.get(id))
            .map(Vec::len)
            .sum();
        let mut bytes = Vec::with_capacity(capacity);
        for &id in ids {
            if let Some(token) = self.token_bytes.get(id) {
                bytes.extend_from_slice(token);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Parse one token or a concatenation of tokens without using the cache.
    pub fn decode_token(token: &str) -> String {
        String::from_utf8_lossy(&parse_token(token)).into_owned()
    }
}

impl From<&[String]> for TokenDecoder {
    fn from(tokens: &[String]) -> Self {
        Self::from_tokens(tokens)
    }
}

impl From<Vec<String>> for TokenDecoder {
    fn from(tokens: Vec<String>) -> Self {
        Self::from_tokens(&tokens)
    }
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Parse the canonical `<xx><yy>...` representation into raw bytes.
pub fn parse_token(token: &str) -> Vec<u8> {
    let bytes = token.as_bytes();
    let (chunks, remainder) = bytes.as_chunks::<4>();
    let mut output = Vec::with_capacity(token.len() / 4);
    if remainder.is_empty()
        && chunks
            .iter()
            .all(|chunk| chunk[0] == b'<' && chunk[3] == b'>')
    {
        for chunk in chunks {
            if let (Some(high), Some(low)) = (hex_nibble(chunk[1]), hex_nibble(chunk[2])) {
                output.push((high << 4) | low);
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_cached_utf8_bytes() {
        let decoder = TokenDecoder::from(vec!["<68><65><6c><6c><6f>".to_string()]);
        assert_eq!(decoder.decode(&[0]), "hello");
        assert_eq!(decoder.token_bytes(0), Some(b"hello".as_slice()));
    }

    #[test]
    fn skips_unknown_ids() {
        let decoder = TokenDecoder::from(vec!["<68>".to_string(), "<69>".to_string()]);
        assert_eq!(decoder.decode(&[0, 99, 1]), "hi");
    }

    #[test]
    fn parses_concatenated_tokens() {
        assert_eq!(TokenDecoder::decode_token("<68><69><20>"), "hi ");
        assert_eq!(TokenDecoder::decode_token("<c3><a9>"), "é");
        assert_eq!(TokenDecoder::decode_token(""), "");
    }
}
