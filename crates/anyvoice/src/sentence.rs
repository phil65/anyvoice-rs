//! Smart incremental sentence segmentation for streaming LLM output.
//!
//! Avoids splitting on decimals (`3.14`), version strings (`v0.5.1`), URLs (`https://...`),
//! ellipses (`...`), and common abbreviations (`Dr.`, `Mr.`, `e.g.`, `i.e.`, `etc.`, `vs.`).

const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie", "e.g", "i.e",
    "fig", "no", "vol", "al", "inc", "ltd", "corp", "dept", "est", "approx", "min", "max",
];

/// Streaming sentence splitter that buffers arbitrary text chunks (e.g. LLM tokens)
/// and emits complete sentences cleanly.
#[derive(Debug, Clone)]
pub struct SentenceSplitter {
    buffer: String,
    min_chars: usize,
}

impl Default for SentenceSplitter {
    fn default() -> Self {
        Self::new(20)
    }
}

impl SentenceSplitter {
    /// Creates a new splitter requiring at least `min_chars` before splitting on `.`/`!`/`?`.
    #[must_use]
    pub fn new(min_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            min_chars,
        }
    }

    /// Feeds a chunk of text and returns all complete sentences ready for synthesis.
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        while let Some(split_idx) = self.find_split_point() {
            let sentence = self.buffer[..split_idx].trim().to_string();
            self.buffer = self.buffer[split_idx..].trim_start().to_string();
            if !sentence.is_empty() {
                out.push(sentence);
            }
        }
        out
    }

    /// Flushes any remaining buffered text at end of stream.
    pub fn flush(&mut self) -> Option<String> {
        let rest = self.buffer.trim().to_string();
        self.buffer.clear();
        if rest.is_empty() { None } else { Some(rest) }
    }

    /// Drops any buffered text without emitting.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    fn find_split_point(&self) -> Option<usize> {
        let s = self.buffer.as_str();
        let bytes = s.as_bytes();
        let mut char_count = 0usize;
        let mut iter = s.char_indices().peekable();

        while let Some((idx, ch)) = iter.next() {
            char_count += 1;

            // Paragraph / explicit line break always splits once we have non-whitespace text.
            if ch == '\n' {
                let end = idx + ch.len_utf8();
                if !s[..idx].trim().is_empty() {
                    return Some(end);
                }
                continue;
            }

            // CJK full-width sentence terminators don't require trailing whitespace.
            if matches!(ch, '。' | '！' | '？') && char_count >= self.min_chars.min(8) {
                return Some(idx + ch.len_utf8());
            }

            if !matches!(ch, '.' | '!' | '?') {
                continue;
            }

            // Consume runs of punctuation (e.g. `...`, `?!`) and optional closing quotes/parens.
            let mut end = idx + ch.len_utf8();
            let mut is_ellipsis = false;
            while let Some(&(_, next_ch)) = iter.peek() {
                if matches!(next_ch, '.' | '!' | '?') {
                    if ch == '.' && next_ch == '.' {
                        is_ellipsis = true;
                    }
                    end += next_ch.len_utf8();
                    iter.next();
                    char_count += 1;
                } else {
                    break;
                }
            }
            while let Some(&(_, next_ch)) = iter.peek() {
                if matches!(next_ch, '"' | '\'' | ')' | ']' | '”' | '’') {
                    end += next_ch.len_utf8();
                    iter.next();
                    char_count += 1;
                } else {
                    break;
                }
            }

            // Need whitespace after ASCII terminators so we don't split mid-URL, mid-decimal,
            // or mid-token when streaming character-by-character.
            let &(_, after) = iter.peek()?;
            if !after.is_whitespace() {
                continue;
            }

            if ch == '.' && !is_ellipsis {
                // Skip decimal / version numbers like `3.14` or `v0.5.1` (handled above when digit follows,
                // plus guard trailing dot after URL or abbreviation).
                if is_abbreviation_before(s, idx) || is_inside_url(s, idx) {
                    continue;
                }
                // Guard single-letter initials like "J. R. R. Tolkien"
                if idx >= 1 && bytes[idx - 1].is_ascii_alphabetic() {
                    let prev_start = idx.saturating_sub(2);
                    if idx == 1 || !bytes[prev_start].is_ascii_alphabetic() {
                        continue;
                    }
                }
            }

            if char_count >= self.min_chars {
                return Some(end);
            }
        }
        None
    }
}

fn is_abbreviation_before(s: &str, dot_idx: usize) -> bool {
    let prefix = &s[..dot_idx];
    let token = prefix
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\''))
        .next()
        .unwrap_or("");
    let lower = token.to_ascii_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
}

fn is_inside_url(s: &str, dot_idx: usize) -> bool {
    let prefix = &s[..dot_idx];
    let token = prefix.rsplit(char::is_whitespace).next().unwrap_or("");
    token.starts_with("http://") || token.starts_with("https://") || token.starts_with("www.")
}

/// Convenience one-shot helper that splits `text` into sentences.
#[must_use]
pub fn split_sentences(text: &str, min_chars: usize) -> Vec<String> {
    let mut splitter = SentenceSplitter::new(min_chars);
    let mut out = splitter.push(text);
    if let Some(last) = splitter.flush() {
        out.push(last);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_normal_sentences_but_preserves_versions_and_abbreviations() {
        let text = "Dr. Smith released FormCAD v0.5.1 today! Check https://example.com/docs for details. It supports e.g. STEP and 3.14 mm fillets.";
        let sentences = split_sentences(text, 10);
        assert_eq!(
            sentences,
            vec![
                "Dr. Smith released FormCAD v0.5.1 today!",
                "Check https://example.com/docs for details.",
                "It supports e.g. STEP and 3.14 mm fillets.",
            ]
        );
    }

    #[test]
    fn streams_token_by_token_incrementally() {
        let mut s = SentenceSplitter::new(10);
        let mut out = Vec::new();
        for tok in ["Hello ", "world, ", "this ", "works! ", "Next ", "one."] {
            out.extend(s.push(tok));
        }
        if let Some(last) = s.flush() {
            out.push(last);
        }
        assert_eq!(out, vec!["Hello world, this works!", "Next one."]);
    }
}
