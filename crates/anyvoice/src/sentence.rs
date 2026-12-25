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
            if has_speakable_text(&sentence) {
                out.push(sentence);
            }
        }
        out
    }

    /// Flushes any remaining buffered text at end of stream.
    pub fn flush(&mut self) -> Option<String> {
        let rest = self.buffer.trim().to_string();
        self.buffer.clear();
        if has_speakable_text(&rest) {
            Some(rest)
        } else {
            None
        }
    }

    /// Drops any buffered text without emitting.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    fn find_split_point(&self) -> Option<usize> {
        let s = self.buffer.as_str();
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
                // plus guard trailing dot after URL, abbreviation, or single-letter initial).
                if is_abbreviation_before(s, idx)
                    || is_inside_url(s, idx)
                    || is_initial_before(s, idx)
                {
                    continue;
                }
            }

            if char_count >= self.min_chars {
                return Some(end);
            }
        }
        None
    }
}

fn has_speakable_text(s: &str) -> bool {
    s.chars().any(char::is_alphanumeric)
}

/// True if the dot at `dot_idx` follows a single letter (`J.`), whatever punctuation is before it
/// (`„J.`, `**J.`, `—J.`). An apostrophe or accent inside a word (`don't.`) is part of the word.
fn is_initial_before(s: &str, dot_idx: usize) -> bool {
    let mut before = s[..dot_idx].chars().rev();
    if !before.next().is_some_and(char::is_alphabetic) {
        return false;
    }
    match before.next() {
        None => true,
        Some('\'' | '’') => before.next().is_none_or(|c| !c.is_alphanumeric()),
        // Combining accents: `schön` may come as `scho` + U+0308 + `n`.
        Some(c) => !c.is_alphanumeric() && !matches!(c, '\u{300}'..='\u{36f}'),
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

    #[test]
    fn splits_after_unicode_words_contractions_and_alphanumeric_tokens() {
        for (input, expected) in [
            (
                "Das ist wirklich sehr schön. Danach gehen wir nach Hause.",
                vec![
                    "Das ist wirklich sehr schön.",
                    "Danach gehen wir nach Hause.",
                ],
            ),
            (
                "Wir wohnen in dieser Straße. Danach gehen wir nach Hause.",
                vec![
                    "Wir wohnen in dieser Straße.",
                    "Danach gehen wir nach Hause.",
                ],
            ),
            (
                "C'est la fin de la soirée. Ensuite nous rentrons.",
                vec!["C'est la fin de la soirée.", "Ensuite nous rentrons."],
            ),
            (
                "Bis bald und viele Grüße. Danach gehen wir.",
                vec!["Bis bald und viele Grüße.", "Danach gehen wir."],
            ),
            (
                "You should not, I really don't. That is all I can say.",
                vec!["You should not, I really don't.", "That is all I can say."],
            ),
            (
                "Tell me whose idea it's. That is all I can say.",
                vec!["Tell me whose idea it's.", "That is all I can say."],
            ),
            (
                "We live in the flat number 4b. That is all I can say.",
                vec!["We live in the flat number 4b.", "That is all I can say."],
            ),
        ] {
            assert_eq!(split_sentences(input, 20), expected, "input: {input}");
        }

        // True single-letter initials must still not split.
        assert_eq!(
            split_sentences("I went there with J. R. R. Tolkien. Then we left.", 20),
            vec!["I went there with J. R. R. Tolkien.", "Then we left."]
        );
        assert_eq!(
            split_sentences("We read J.-P. Sartre yesterday. It was great.", 10),
            vec!["We read J.-P. Sartre yesterday.", "It was great."]
        );
    }

    #[test]
    fn keeps_initials_after_quotes_markup_and_dashes() {
        for first in [
            "Das Buch ist von „J. R. R. Tolkien“ geschrieben.",
            "This book is by **J. K. Rowling** and it is good.",
            "The author of this book—J. K. Rowling—wrote more.",
            "See the books of Tolkien/J. K. Rowling here now.",
            "They all like to read ‘J. K. Rowling’ in bed.",
        ] {
            assert_eq!(
                split_sentences(&format!("{first} Then we left."), 20),
                vec![first, "Then we left."]
            );
        }
        // A decomposed umlaut is not a word boundary.
        assert_eq!(
            split_sentences("Das ist wirklich sehr scho\u{308}n. Danach gehen wir.", 20).len(),
            2
        );
    }

    #[test]
    fn drops_non_alphanumeric_lines_and_trailing_punctuation() {
        let mut s = SentenceSplitter::new(5);
        let mut out = Vec::new();
        for tok in [
            "First part. ",
            "It is over.\n",
            "---\n",
            "```\n",
            "🎉\n",
            "Second part. ",
            "Goes on. ",
            "And ends.\n---",
        ] {
            out.extend(s.push(tok));
        }
        if let Some(last) = s.flush() {
            out.push(last);
        }
        assert_eq!(
            out,
            vec![
                "First part.",
                "It is over.",
                "Second part.",
                "Goes on.",
                "And ends.",
            ]
        );
        assert!(split_sentences("---", 5).is_empty());
        assert!(split_sentences("🎉 🔥", 5).is_empty());
        assert_eq!(split_sentences("你好！世界。", 2), vec!["你好！", "世界。"]);
    }
}
