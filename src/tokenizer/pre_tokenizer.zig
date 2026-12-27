// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

/// Pre-tokenizers for HuggingFace TokenizerFast format.
///
/// Supports:
///   - Sequence: compose multiple pre-tokenizers in order
///   - Split: regex-based splitting (specialized for DeepSeek/Llama-3 patterns)
///   - ByteLevel: byte-to-Unicode mapping (GPT-2 style)
///
/// No external regex library is used; instead, each Split pattern has a
/// dedicated matcher that understands the exact Unicode categories needed.
const std = @import("std");

// ============================================================================
// Byte-level encoding (GPT-2 / DeepSeek)
// ============================================================================

/// Build the 256-byte → Unicode codepoint table used by ByteLevel BPE.
/// Mirrors the Python `bytes_to_unicode()` in transformers.
fn initBytesToUnicode() [256]u21 {
    var result: [256]u21 = undefined;

    // Bytes that keep their original value
    var bs: [256]u8 = undefined;
    var bs_len: usize = 0;

    for (0x21..0x7F) |b| {
        bs[bs_len] = @intCast(b);
        bs_len += 1;
    }
    for (0xA1..0xAD) |b| {
        bs[bs_len] = @intCast(b);
        bs_len += 1;
    }
    for (0xAE..0x100) |b| {
        bs[bs_len] = @intCast(b);
        bs_len += 1;
    }

    for (bs[0..bs_len]) |b| {
        result[b] = b;
    }

    var n: u21 = 0;
    for (0..256) |b| {
        var found = false;
        for (bs[0..bs_len]) |bb| {
            if (bb == b) {
                found = true;
                break;
            }
        }
        if (!found) {
            result[b] = 0x100 + n;
            n += 1;
        }
    }

    return result;
}

const bytes_to_unicode_table: [256]u21 = blk: {
    @setEvalBranchQuota(100_000);
    break :blk initBytesToUnicode();
};

// Precomputed reverse table for codepoints 0x100..0x17F (-1 = unmapped).
// Only 0x100..0x143 are populated; 0x144..0x17F stay -1 to avoid UB on Latin Extended-A.
const byte_level_reverse_table: [0x80]i16 = blk: {
    var reverse: [0x80]i16 = @splat(-1);
    for (0..256) |b| {
        const cp = bytes_to_unicode_table[b];
        if (cp >= 0x100 and cp < 0x180) reverse[cp - 0x100] = @intCast(b);
    }
    break :blk reverse;
};

const ByteUtf8 = struct { bytes: [2]u8, len: u2 };

/// Precomputed UTF-8 encodings for all 256 ByteLevel codepoints (all <= 0x143, so 1..2 bytes).
const bytes_to_utf8_table: [256]ByteUtf8 = blk: {
    @setEvalBranchQuota(100_000);
    var tbl: [256]ByteUtf8 = undefined;
    for (0..256) |b| {
        const cp = bytes_to_unicode_table[b];
        if (cp <= 0x7F) {
            tbl[b] = .{ .bytes = .{ @intCast(cp), 0 }, .len = 1 };
        } else {
            tbl[b] = .{
                .bytes = .{
                    @intCast(0b11000000 | (cp >> 6)),
                    @intCast(0b10000000 | (cp & 0b00111111)),
                },
                .len = 2,
            };
        }
    }
    break :blk tbl;
};

pub fn getBytesToUnicode() [256]u21 {
    return bytes_to_unicode_table;
}

const CpRange = struct { u21, u21 };

inline fn inRanges(cp: u21, comptime ranges: []const CpRange) bool {
    inline for (ranges) |r| {
        if (cp >= r[0] and cp <= r[1]) return true;
    }
    return false;
}

fn replaceAll(allocator: std.mem.Allocator, text: []const u8, pattern: []const u8, content: []const u8) error{OutOfMemory}![]const u8 {
    if (pattern.len == 0) return try allocator.dupe(u8, text);
    const first = std.mem.indexOf(u8, text, pattern) orelse return try allocator.dupe(u8, text);
    var result = std.ArrayList(u8).empty;
    errdefer result.deinit(allocator);
    try result.ensureTotalCapacity(allocator, text.len);
    var pos: usize = 0;
    var hit: ?usize = first;
    while (hit) |idx| {
        try result.appendSlice(allocator, text[pos..idx]);
        try result.appendSlice(allocator, content);
        pos = idx + pattern.len;
        hit = std.mem.indexOfPos(u8, text, pos, pattern);
    }
    try result.appendSlice(allocator, text[pos..]);
    return result.toOwnedSlice(allocator);
}

fn utf8ByteSequenceLength(first_byte: u8) u3 {
    if (first_byte < 0b10000000) return 1;
    if (first_byte < 0b11100000) return 2;
    if (first_byte < 0b11110000) return 3;
    return 4;
}

fn decodeCp(text: []const u8) !struct { cp: u21, len: u3 } {
    if (text.len == 0) return error.InvalidUtf8;
    const len = utf8ByteSequenceLength(text[0]);
    if (text.len < len) return error.InvalidUtf8;
    const cp = try std.unicode.utf8Decode(text[0..len]);
    return .{ .cp = cp, .len = len };
}

fn isNewlineCp(cp: u21) bool {
    return cp == '\n' or cp == '\r' or cp == 0x85 or cp == 0x0B or cp == 0x0C;
}

fn isWhitespaceCp(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isAsciiLetter(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z');
}

fn isPunctuationCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ 0x21, 0x2F },     .{ 0x3A, 0x40 },     .{ 0x5B, 0x60 },     .{ 0x7B, 0x7E },
        .{ 0x2000, 0x206F }, .{ 0x2E00, 0x2E7F }, .{ 0x3000, 0x303F }, .{ 0xFE10, 0xFE1F },
        .{ 0xFE30, 0xFE4F }, .{ 0xFE50, 0xFE6F }, .{ 0xFF00, 0xFFEF },
    });
}

fn isSymbolCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ 0x20A0, 0x20CF }, .{ 0x2100, 0x214F }, .{ 0x2190, 0x2BFF },
    });
}

fn isLetterCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ 'A', 'Z' },       .{ 'a', 'z' },       .{ 0xC0, 0xD6 },     .{ 0xD8, 0xF6 },
        .{ 0xF8, 0x24F },    .{ 0x370, 0x3FF },   .{ 0x400, 0x52F },   .{ 0x600, 0x6FF },
        .{ 0x750, 0x77F },   .{ 0x1100, 0x11FF }, .{ 0x1E00, 0x1FFF }, .{ 0x3040, 0x30FF },
        .{ 0x3130, 0x318F }, .{ 0x3400, 0x4DBF }, .{ 0x4E00, 0x9FFF }, .{ 0xAC00, 0xD7AF },
    });
}

fn isMarkCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ 0x0300, 0x036F }, .{ 0x1AB0, 0x1AFF }, .{ 0x1DC0, 0x1DFF },
        .{ 0x20D0, 0x20FF }, .{ 0xFE20, 0xFE2F },
    });
}

fn isNumberCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ '0', '9' },       .{ 0x660, 0x669 },   .{ 0x6F0, 0x6F9 },   .{ 0x966, 0x96F },
        .{ 0x9E6, 0x9EF },   .{ 0xA66, 0xA6F },   .{ 0xAE6, 0xAEF },   .{ 0xB66, 0xB6F },
        .{ 0xBE6, 0xBEF },   .{ 0xC66, 0xC6F },   .{ 0xCE6, 0xCEF },   .{ 0xD66, 0xD6F },
        .{ 0xE50, 0xE59 },   .{ 0xED0, 0xED9 },   .{ 0xF20, 0xF29 },   .{ 0x1040, 0x1049 },
        .{ 0x17E0, 0x17E9 }, .{ 0x1810, 0x1819 }, .{ 0xFF10, 0xFF19 },
    });
}

fn isCjkKanaCp(cp: u21) bool {
    return inRanges(cp, &.{
        .{ 0x4E00, 0x9FFF }, .{ 0x3400, 0x4DBF }, .{ 0x3040, 0x30FF },
        .{ 0x31F0, 0x31FF }, .{ 0xF900, 0xFAFF }, .{ 0x2E80, 0x2EFF },
        .{ 0x2F00, 0x2FDF }, .{ 0x3005, 0x3007 },
    });
}

// ============================================================================
// Pattern matching for Split pre-tokenizer
// ============================================================================

pub const Pattern = union(enum) {
    digits_1_3,
    cjk_kana,
    deepseek_word,
    qwen_word,
    o200k_word,
    literal_string: []const u8,
};

const MatchResult = struct { start: usize, end: usize };

fn matchPattern(pat: Pattern, text: []const u8) MatchResult {
    if (text.len == 0) return .{ .start = 0, .end = 0 };

    switch (pat) {
        .literal_string => |lit| {
            if (lit.len == 0) return .{ .start = 0, .end = 0 };
            if (std.mem.indexOf(u8, text, lit)) |idx| {
                return .{ .start = idx, .end = idx + lit.len };
            }
            return .{ .start = 0, .end = 0 };
        },
        .digits_1_3 => {
            var i: usize = 0;
            while (i < text.len) {
                const res = decodeCp(text[i..]) catch {
                    i += 1;
                    continue;
                };
                if (isNumberCp(res.cp)) {
                    var end = i + res.len;
                    var count: usize = 1;
                    while (count < 3 and end < text.len) {
                        const next = decodeCp(text[end..]) catch break;
                        if (!isNumberCp(next.cp)) break;
                        end += next.len;
                        count += 1;
                    }
                    return .{ .start = i, .end = end };
                }
                i += res.len;
            }
        },
        .cjk_kana => {
            var i: usize = 0;
            while (i < text.len) {
                const res = decodeCp(text[i..]) catch {
                    i += 1;
                    continue;
                };
                if (isCjkKanaCp(res.cp)) {
                    var end = i + res.len;
                    while (end < text.len) {
                        const next = decodeCp(text[end..]) catch break;
                        if (!isCjkKanaCp(next.cp)) break;
                        end += next.len;
                    }
                    return .{ .start = i, .end = end };
                }
                i += res.len;
            }
        },
        .deepseek_word => {
            return matchDeepseekWord(text);
        },
        .qwen_word => {
            return matchQwenWord(text);
        },
        .o200k_word => {
            return matchO200kWord(text);
        },
    }

    return .{ .start = 0, .end = 0 };
}

/// Qwen2/Qwen3 GPT-4-style Split pattern:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
///    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// Leftmost-first alternation (Rust regex / HF tokenizers semantics); each
/// alternative is greedy. Without this matcher the Qwen tokenizer.json Split
/// was skipped, leaving the WHOLE prompt as one BPE segment — O(n²) merges
/// (measured 12 s for a 1618-token prompt, 2026-10-30).
fn matchQwenWord(text: []const u8) MatchResult {
    var pos: usize = 0;
    while (pos < text.len) {
        if (qwenMatchAt(text, pos)) |end| {
            return .{ .start = pos, .end = end };
        }
        const res = decodeCp(text[pos..]) catch {
            pos += 1;
            continue;
        };
        pos += res.len;
    }
    return .{ .start = 0, .end = 0 };
}

/// Try the seven alternatives IN ORDER at byte offset `i`; return the end
/// offset of the first that matches, or null.
fn qwenMatchAt(text: []const u8, i: usize) ?usize {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (i < text.len and text[i] == '\'') {
        inline for (.{ "'re", "'ve", "'ll", "'s", "'t", "'m", "'d" }) |tail| {
            if (i + tail.len <= text.len and std.ascii.eqlIgnoreCase(text[i .. i + tail.len], tail)) {
                return i + tail.len;
            }
        }
    }

    const cp0 = decodeCp(text[i..]) catch return null;
    const is_l = isLetterCp(cp0.cp);
    const is_n = isNumberCp(cp0.cp);
    const is_ws = isWhitespaceCp(cp0.cp);
    const is_nl = cp0.cp == '\r' or cp0.cp == '\n';

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_l) {
        var end = i;
        while (end < text.len) {
            const r = decodeCp(text[end..]) catch break;
            if (!isLetterCp(r.cp)) break;
            end += r.len;
        }
        return end;
    }
    if (!is_nl and !is_n and i + cp0.len < text.len) {
        // optional prefix char, only when a letter immediately follows
        if (decodeCp(text[i + cp0.len ..]) catch null) |nxt| {
            if (isLetterCp(nxt.cp)) {
                var end = i + cp0.len;
                while (end < text.len) {
                    const r = decodeCp(text[end..]) catch break;
                    if (!isLetterCp(r.cp)) break;
                    end += r.len;
                }
                return end;
            }
        }
    }

    // 3. \p{N} (single number char)
    if (is_n) return i + cp0.len;

    // 4. " "?[^\s\p{L}\p{N}]+[\r\n]*
    {
        var j = i;
        if (text[i] == ' ') {
            if (i + 1 < text.len) {
                const nxt = decodeCp(text[i + 1 ..]) catch return null;
                if (!isWhitespaceCp(nxt.cp) and !isLetterCp(nxt.cp) and !isNumberCp(nxt.cp)) j = i + 1;
            }
        }
        var end = j;
        var count: usize = 0;
        while (end < text.len) {
            const r = decodeCp(text[end..]) catch break;
            if (isWhitespaceCp(r.cp) or isLetterCp(r.cp) or isNumberCp(r.cp)) break;
            end += r.len;
            count += 1;
        }
        if (count > 0) {
            while (end < text.len and (text[end] == '\r' or text[end] == '\n')) end += 1;
            return end;
        }
    }

    // 5-7. whitespace alternatives
    if (is_ws) {
        var end = i;
        var last_start = i;
        var has_nl = false;
        while (end < text.len) {
            const r = decodeCp(text[end..]) catch break;
            if (!isWhitespaceCp(r.cp)) break;
            last_start = end;
            if (r.cp == '\r' or r.cp == '\n') has_nl = true;
            end += r.len;
        }
        // 5. \s*[\r\n]+ : run contains a newline; the match must END on a
        //    newline (backtrack trailing non-newline whitespace).
        if (has_nl) {
            var e2 = end;
            while (e2 > i and text[e2 - 1] != '\r' and text[e2 - 1] != '\n') e2 -= 1;
            if (e2 > i) return e2;
        }
        // 6. \s+(?!\S): followed by end-of-text or whitespace; greedy \s+
        //    backtracks one whitespace char when the lookahead fails.
        if (end >= text.len) return end;
        const nxt = decodeCp(text[end..]) catch return end;
        if (isWhitespaceCp(nxt.cp)) return end;
        if (last_start > i) return last_start;
        return end; // alt 7: \s+ plain (single ws char, or lookahead ok path)
    }
    return null;
}

/// Case class for the o200k letter alternatives. Lu/Ll use simple tables
/// for Latin, Greek and Cyrillic; other letters count as Lo (in both sets).
const CaseClass = enum { upper, lower, other };

fn letterCase(cp: u21) CaseClass {
    if (cp >= 'A' and cp <= 'Z') return .upper;
    if (cp >= 'a' and cp <= 'z') return .lower;
    if (cp >= 0xC0 and cp <= 0xDE) return .upper;
    if (cp >= 0xDF and cp <= 0xFF) return .lower;
    if ((cp >= 0x100 and cp <= 0x137) or (cp >= 0x14A and cp <= 0x177) or (cp >= 0x1E00 and cp <= 0x1EFF))
        return if (cp % 2 == 0) .upper else .lower;
    if ((cp >= 0x139 and cp <= 0x148) or (cp >= 0x179 and cp <= 0x17E))
        return if (cp % 2 == 1) .upper else .lower;
    if (cp == 0x178 or cp == 0x386 or (cp >= 0x388 and cp <= 0x38F) or (cp >= 0x391 and cp <= 0x3AB)) return .upper;
    if (cp >= 0x3AC and cp <= 0x3CE) return .lower;
    if (cp >= 0x400 and cp <= 0x42F) return .upper;
    if (cp >= 0x430 and cp <= 0x45F) return .lower;
    if (cp >= 0x460 and cp <= 0x4FF) return if (cp % 2 == 0) .upper else .lower;
    return .other;
}

/// o200k-style Split pattern (Inkling 2 tokenizer.json):
///   [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]*[Ll Lm Lo M]+(?i:'s|...)?
///   |[^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]+[Ll Lm Lo M]*(?i:'s|...)?
///   |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// Both letter alternatives end at the same offset (upper-class run, then
/// lower-class run), so they are matched as one.
fn matchO200kWord(text: []const u8) MatchResult {
    var pos: usize = 0;
    while (pos < text.len) {
        if (o200kMatchAt(text, pos)) |end| return .{ .start = pos, .end = end };
        const res = decodeCp(text[pos..]) catch {
            pos += 1;
            continue;
        };
        pos += res.len;
    }
    return .{ .start = 0, .end = 0 };
}

fn isO200kLetter(cp: u21) bool {
    return isLetterCp(cp) or isMarkCp(cp);
}

/// End of the letter body at `s`: run of non-lower letters, then run of
/// non-upper letters, then an optional contraction. Null when empty.
fn o200kLetters(text: []const u8, s: usize) ?usize {
    var end = s;
    while (end < text.len) {
        const r = decodeCp(text[end..]) catch break;
        if (!isO200kLetter(r.cp) or letterCase(r.cp) == .lower) break;
        end += r.len;
    }
    while (end < text.len) {
        const r = decodeCp(text[end..]) catch break;
        if (!isO200kLetter(r.cp) or letterCase(r.cp) == .upper) break;
        end += r.len;
    }
    if (end == s) return null;
    if (end < text.len and text[end] == '\'') {
        inline for (.{ "'re", "'ve", "'ll", "'s", "'t", "'m", "'d" }) |tail| {
            if (end + tail.len <= text.len and std.ascii.eqlIgnoreCase(text[end .. end + tail.len], tail)) return end + tail.len;
        }
    }
    return end;
}

fn o200kMatchAt(text: []const u8, i: usize) ?usize {
    const cp0 = decodeCp(text[i..]) catch return null;
    const is_l = isO200kLetter(cp0.cp);
    const is_n = isNumberCp(cp0.cp);
    const is_nl = cp0.cp == '\r' or cp0.cp == '\n';

    // 1-2. optional prefix + letter body
    if (!is_l and !is_n and !is_nl) {
        if (o200kLetters(text, i + cp0.len)) |end| return end;
    }
    if (is_l) return o200kLetters(text, i);

    // 3. \p{N}{1,3}
    if (is_n) {
        var end = i + cp0.len;
        var count: usize = 1;
        while (count < 3 and end < text.len) {
            const r = decodeCp(text[end..]) catch break;
            if (!isNumberCp(r.cp)) break;
            end += r.len;
            count += 1;
        }
        return end;
    }

    // 4. " "?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        var j = i;
        if (text[i] == ' ' and i + 1 < text.len) {
            const nxt = decodeCp(text[i + 1 ..]) catch return null;
            if (!isWhitespaceCp(nxt.cp) and !isO200kLetter(nxt.cp) and !isNumberCp(nxt.cp)) j = i + 1;
        }
        var end = j;
        var count: usize = 0;
        while (end < text.len) {
            const r = decodeCp(text[end..]) catch break;
            if (isWhitespaceCp(r.cp) or isO200kLetter(r.cp) or isNumberCp(r.cp)) break;
            end += r.len;
            count += 1;
        }
        if (count > 0) {
            while (end < text.len and (text[end] == '\r' or text[end] == '\n' or text[end] == '/')) end += 1;
            return end;
        }
    }

    // 5-7. whitespace alternatives (same as the Qwen pattern)
    if (isWhitespaceCp(cp0.cp)) return qwenMatchAt(text, i);
    return null;
}

/// DeepSeek pattern 3 (adapted from cl100k_base style).
/// Searches for the left-most match using left-priority, greedy branches.
fn matchDeepseekWord(text: []const u8) MatchResult {
    if (text.len == 0) return .{ .start = 0, .end = 0 };

    var pos: usize = 0;
    while (pos < text.len) {
        const res0 = decodeCp(text[pos..]) catch {
            pos += 1;
            continue;
        };

        // Branch 1: punctuation followed by ASCII letters
        if (isPunctuationCp(res0.cp)) {
            var j: usize = pos + res0.len;
            while (j < text.len) {
                if (!isAsciiLetter(text[j])) break;
                j += 1;
            }
            if (j > pos + res0.len) return .{ .start = pos, .end = j };
        }

        // Branch 2: optional non-letter/punct/symbol prefix, then letters/marks
        {
            var j: usize = pos;
            if (j < text.len) {
                const res = decodeCp(text[j..]) catch {
                    pos += res0.len;
                    continue;
                };
                if (!isNewlineCp(res.cp) and !isLetterCp(res.cp) and !isPunctuationCp(res.cp) and !isSymbolCp(res.cp)) {
                    j += res.len;
                }
            }
            const start_letters = j;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isLetterCp(res.cp) and !isMarkCp(res.cp)) break;
                j += res.len;
            }
            if (j > start_letters) return .{ .start = pos, .end = j };
        }

        // Branch 3: optional space, then punctuation/symbols, then optional newlines
        {
            var j: usize = pos;
            if (j < text.len and text[j] == ' ') j += 1;
            const start_punct = j;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isPunctuationCp(res.cp) and !isSymbolCp(res.cp)) break;
                j += res.len;
            }
            if (j > start_punct) {
                while (j < text.len) {
                    const res = decodeCp(text[j..]) catch break;
                    if (!isNewlineCp(res.cp)) break;
                    j += res.len;
                }
                return .{ .start = pos, .end = j };
            }
        }

        // Branch 4: optional non-newline whitespace, then newlines
        {
            var j: usize = pos;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isWhitespaceCp(res.cp) or isNewlineCp(res.cp)) break;
                j += res.len;
            }
            const start_newlines = j;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isNewlineCp(res.cp)) break;
                j += res.len;
            }
            if (j > start_newlines) return .{ .start = pos, .end = j };
        }

        // Branch 5: whitespace not followed by non-whitespace
        {
            var j: usize = pos;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isWhitespaceCp(res.cp)) break;
                j += res.len;
            }
            if (j > pos) {
                if (j >= text.len) {
                    return .{ .start = pos, .end = j };
                }
                const res = decodeCp(text[j..]) catch return .{ .start = pos, .end = j };
                if (isWhitespaceCp(res.cp)) {
                    return .{ .start = pos, .end = j };
                }
            }
        }

        // Branch 6: any whitespace
        {
            var j: usize = pos;
            while (j < text.len) {
                const res = decodeCp(text[j..]) catch break;
                if (!isWhitespaceCp(res.cp)) break;
                j += res.len;
            }
            if (j > pos) return .{ .start = pos, .end = j };
        }

        pos += res0.len;
    }

    return .{ .start = 0, .end = 0 };
}

// ============================================================================
// PreTokenizer types
// ============================================================================

pub const PreTokenizer = union(enum) {
    sequence: Sequence,
    split: Split,
    byte_level: ByteLevel,

    pub fn preTokenize(self: PreTokenizer, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}!std.ArrayList([]const u8) {
        switch (self) {
            .sequence => |s| return s.preTokenize(allocator, text),
            .split => |sp| return sp.preTokenize(allocator, text),
            .byte_level => |bl| return bl.preTokenize(allocator, text),
        }
    }

    /// Arena-backed pre-tokenization: slices `text` directly without per-token dupes
    /// and packs ByteLevel output into one flat arena buffer (-80% encode allocations).
    pub fn preTokenizeArena(self: PreTokenizer, arena_alloc: std.mem.Allocator, text: []const u8) error{OutOfMemory}!std.ArrayList([]const u8) {
        var out = std.ArrayList([]const u8).empty;
        try self.preTokenizeInto(arena_alloc, text, &out, null);
        return out;
    }

    fn preTokenizeInto(
        self: PreTokenizer,
        arena_alloc: std.mem.Allocator,
        text: []const u8,
        out: *std.ArrayList([]const u8),
        byte_buf: ?*std.ArrayList(u8),
    ) error{OutOfMemory}!void {
        switch (self) {
            .sequence => |s| {
                var cur = std.ArrayList([]const u8).empty;
                var next = std.ArrayList([]const u8).empty;
                var owned_buf = std.ArrayList(u8).empty;
                try cur.append(arena_alloc, text);
                for (s.pretokenizers) |pt| {
                    next.clearRetainingCapacity();
                    if (pt == .byte_level) {
                        // Reserve upper bound (2x input) upfront so ByteLevel slices stay stable.
                        var total_in: usize = 0;
                        for (cur.items) |tok| total_in += tok.len + 1;
                        owned_buf = std.ArrayList(u8).empty;
                        try owned_buf.ensureTotalCapacity(arena_alloc, total_in * 2);
                        for (cur.items) |tok| try pt.preTokenizeInto(arena_alloc, tok, &next, &owned_buf);
                    } else {
                        for (cur.items) |tok| try pt.preTokenizeInto(arena_alloc, tok, &next, null);
                    }
                    std.mem.swap(std.ArrayList([]const u8), &cur, &next);
                }
                try out.appendSlice(arena_alloc, cur.items);
            },
            .split => |sp| try sp.splitBorrowing(arena_alloc, text, out),
            .byte_level => |bl| {
                if (byte_buf) |bb| {
                    const start = bb.items.len;
                    bl.appendEncodedAssumeCapacity(text, bb);
                    try out.append(arena_alloc, bb.items[start..]);
                } else {
                    try out.append(arena_alloc, try bl.encodeSlice(arena_alloc, text));
                }
            },
        }
    }

    pub fn deinit(self: *PreTokenizer, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .sequence => |*s| s.deinit(allocator),
            .split => |*sp| sp.deinit(allocator),
            .byte_level => {},
        }
    }
};

pub const Sequence = struct {
    pretokenizers: []PreTokenizer,

    pub fn preTokenize(self: Sequence, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}!std.ArrayList([]const u8) {
        var tokens = std.ArrayList([]const u8).empty;
        errdefer {
            for (tokens.items) |t| allocator.free(t);
            tokens.deinit(allocator);
        }
        try tokens.append(allocator, try allocator.dupe(u8, text));

        for (self.pretokenizers) |pt| {
            var new_tokens = std.ArrayList([]const u8).empty;
            errdefer {
                for (new_tokens.items) |t| allocator.free(t);
                new_tokens.deinit(allocator);
            }

            for (tokens.items) |token| {
                var sub = try pt.preTokenize(allocator, token);
                defer sub.deinit(allocator);
                for (sub.items) |s| {
                    try new_tokens.append(allocator, s);
                }
            }

            for (tokens.items) |t| allocator.free(t);
            tokens.deinit(allocator);
            tokens = new_tokens;
        }

        return tokens;
    }

    pub fn deinit(self: *Sequence, allocator: std.mem.Allocator) void {
        for (self.pretokenizers) |*pt| {
            pt.deinit(allocator);
        }
        allocator.free(self.pretokenizers);
    }
};

pub const Split = struct {
    pattern: Pattern,
    behavior: Behavior,
    invert: bool,

    pub const Behavior = enum {
        isolated,
        removed,
        merged_with_previous,
        merged_with_next,
        contiguous,
    };

    pub fn preTokenize(self: Split, allocator: std.mem.Allocator, text: []const u8) !std.ArrayList([]const u8) {
        var result = std.ArrayList([]const u8).empty;
        errdefer {
            for (result.items) |t| allocator.free(t);
            result.deinit(allocator);
        }

        var pos: usize = 0;
        while (pos < text.len) {
            const m = matchPattern(self.pattern, text[pos..]);
            if (m.end == 0) {
                // No more matches, add remaining text
                const remaining = try allocator.dupe(u8, text[pos..]);
                try result.append(allocator, remaining);
                break;
            }

            if (self.invert) {
                if (m.start > 0) {
                    const prefix = try allocator.dupe(u8, text[pos .. pos + m.start]);
                    try result.append(allocator, prefix);
                }
                const matched = try allocator.dupe(u8, text[pos + m.start .. pos + m.end]);
                try result.append(allocator, matched);
            } else {
                switch (self.behavior) {
                    .removed => {
                        if (m.start > 0) {
                            try result.append(allocator, try allocator.dupe(u8, text[pos .. pos + m.start]));
                        }
                    },
                    .merged_with_previous => {
                        if (m.start > 0) {
                            try result.append(allocator, try allocator.dupe(u8, text[pos .. pos + m.end]));
                        } else if (result.items.len > 0) {
                            const prev = result.items[result.items.len - 1];
                            const merged = try std.mem.concat(allocator, u8, &.{ prev, text[pos .. pos + m.end] });
                            allocator.free(prev);
                            result.items[result.items.len - 1] = merged;
                        } else {
                            try result.append(allocator, try allocator.dupe(u8, text[pos .. pos + m.end]));
                        }
                    },
                    else => {
                        if (m.start > 0) {
                            const prefix = try allocator.dupe(u8, text[pos .. pos + m.start]);
                            try result.append(allocator, prefix);
                        }
                        const matched = try allocator.dupe(u8, text[pos + m.start .. pos + m.end]);
                        try result.append(allocator, matched);
                    },
                }
            }

            pos += m.end;
        }

        return result;
    }

    fn splitBorrowing(self: Split, arena_alloc: std.mem.Allocator, text: []const u8, result: *std.ArrayList([]const u8)) error{OutOfMemory}!void {
        const base_len = result.items.len;
        var pos: usize = 0;
        while (pos < text.len) {
            const m = matchPattern(self.pattern, text[pos..]);
            if (m.end == 0) {
                try result.append(arena_alloc, text[pos..]);
                break;
            }
            if (self.invert or (self.behavior != .removed and self.behavior != .merged_with_previous)) {
                if (m.start > 0) try result.append(arena_alloc, text[pos .. pos + m.start]);
                try result.append(arena_alloc, text[pos + m.start .. pos + m.end]);
            } else if (self.behavior == .removed) {
                if (m.start > 0) try result.append(arena_alloc, text[pos .. pos + m.start]);
            } else {
                if (m.start > 0) {
                    try result.append(arena_alloc, text[pos .. pos + m.end]);
                } else if (result.items.len > base_len) {
                    const prev = result.items[result.items.len - 1];
                    result.items[result.items.len - 1] = try std.mem.concat(arena_alloc, u8, &.{ prev, text[pos .. pos + m.end] });
                } else {
                    try result.append(arena_alloc, text[pos .. pos + m.end]);
                }
            }
            pos += m.end;
        }
    }

    pub fn deinit(self: *Split, allocator: std.mem.Allocator) void {
        switch (self.pattern) {
            .literal_string => |s| allocator.free(s),
            else => {},
        }
    }
};

pub const ByteLevel = struct {
    add_prefix_space: bool,

    fn encodeSlice(self: ByteLevel, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]u8 {
        const add_sp = self.add_prefix_space and (text.len == 0 or text[0] != ' ');
        var out_len: usize = if (add_sp) bytes_to_utf8_table[' '].len else 0;
        for (text) |byte| out_len += bytes_to_utf8_table[byte].len;
        const out = try allocator.alloc(u8, out_len);
        var pos: usize = 0;
        if (add_sp) {
            const e = bytes_to_utf8_table[' '];
            @memcpy(out[pos .. pos + e.len], e.bytes[0..e.len]);
            pos += e.len;
        }
        for (text) |byte| {
            const e = bytes_to_utf8_table[byte];
            @memcpy(out[pos .. pos + e.len], e.bytes[0..e.len]);
            pos += e.len;
        }
        return out;
    }

    fn appendEncodedAssumeCapacity(self: ByteLevel, text: []const u8, out: *std.ArrayList(u8)) void {
        if (self.add_prefix_space and (text.len == 0 or text[0] != ' ')) {
            const e = bytes_to_utf8_table[' '];
            out.appendSliceAssumeCapacity(e.bytes[0..e.len]);
        }
        for (text) |byte| {
            const e = bytes_to_utf8_table[byte];
            out.appendSliceAssumeCapacity(e.bytes[0..e.len]);
        }
    }

    pub fn preTokenize(self: ByteLevel, allocator: std.mem.Allocator, text: []const u8) !std.ArrayList([]const u8) {
        var result = std.ArrayList([]const u8).empty;
        errdefer {
            for (result.items) |t| allocator.free(t);
            result.deinit(allocator);
        }
        try result.append(allocator, try self.encodeSlice(allocator, text));
        return result;
    }
};

// ============================================================================
// Decoder types
// ============================================================================

pub const Decoder = union(enum) {
    byte_level: ByteLevelDecoder,
    replace: ReplaceDecoder,
    fuse: FuseDecoder,
    strip: StripDecoder,
    byte_fallback: ByteFallbackDecoder,
    sequence: SequenceDecoder,

    pub fn decode(self: Decoder, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        switch (self) {
            .byte_level => |bl| return bl.decode(allocator, text),
            .replace => |r| return r.decode(allocator, text),
            .fuse => |f| return f.decode(allocator, text),
            .strip => |s| return s.decode(allocator, text),
            .byte_fallback => |bf| return bf.decode(allocator, text),
            .sequence => |seq| return seq.decode(allocator, text),
        }
    }

    pub fn deinit(self: *Decoder, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .byte_level => {},
            .replace => |*r| r.deinit(allocator),
            .fuse => {},
            .strip => |*s| s.deinit(allocator),
            .byte_fallback => {},
            .sequence => |*seq| seq.deinit(allocator),
        }
    }
};

pub const ByteFallbackDecoder = struct {
    pub fn decode(_: ByteFallbackDecoder, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        var result = std.ArrayList(u8).empty;
        errdefer result.deinit(allocator);

        var i: usize = 0;
        while (i < text.len) {
            if (i + 6 <= text.len and
                text[i] == '<' and
                text[i + 1] == '0' and
                text[i + 2] == 'x' and
                text[i + 5] == '>')
            {
                const hex_str = text[i + 3 .. i + 5];
                if (std.fmt.parseInt(u8, hex_str, 16)) |byte| {
                    try result.append(allocator, byte);
                    i += 6;
                    continue;
                } else |_| {}
            }
            try result.append(allocator, text[i]);
            i += 1;
        }

        return result.toOwnedSlice(allocator);
    }
};

pub const SequenceDecoder = struct {
    decoders: []Decoder,

    pub fn decode(self: SequenceDecoder, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        var current: ?[]const u8 = null;
        errdefer if (current) |c| allocator.free(c);

        for (self.decoders) |dec| {
            // FuseDecoder is a no-op once tokens are already concatenated.
            if (dec == .fuse) continue;
            const next = try dec.decode(allocator, current orelse text);
            if (current) |c| allocator.free(c);
            current = next;
        }

        return current orelse try allocator.dupe(u8, text);
    }

    pub fn deinit(self: *SequenceDecoder, allocator: std.mem.Allocator) void {
        for (self.decoders) |*d| {
            d.deinit(allocator);
        }
        allocator.free(self.decoders);
    }
};

pub const ByteLevelDecoder = struct {
    add_prefix_space: bool,

    /// Reverse the bytes_to_unicode mapping.
    pub fn decode(self: ByteLevelDecoder, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        // Every mapped codepoint produces 1 byte (<= its UTF-8 length), and fallback
        // copies raw UTF-8 bytes verbatim, so decoded output never exceeds text.len.
        var out = try allocator.alloc(u8, text.len);
        errdefer allocator.free(out);
        var out_pos: usize = 0;

        var i: usize = 0;
        var first = true;
        while (i < text.len) {
            const cp_res = decodeCp(text[i..]) catch {
                i += 1;
                continue;
            };
            const cp = cp_res.cp;
            const len = cp_res.len;

            var byte: u8 = undefined;
            if (cp < 0x100) {
                byte = @intCast(cp);
            } else if (cp >= 0x100 and cp < 0x180 and byte_level_reverse_table[cp - 0x100] >= 0) {
                byte = @intCast(byte_level_reverse_table[cp - 0x100]);
            } else {
                @memcpy(out[out_pos .. out_pos + len], text[i .. i + len]);
                out_pos += len;
                i += len;
                first = false;
                continue;
            }

            if (self.add_prefix_space and first and byte == ' ') {
                i += len;
                first = false;
                continue;
            }

            out[out_pos] = byte;
            out_pos += 1;
            i += len;
            first = false;
        }

        return try allocator.realloc(out, out_pos);
    }
};

pub const ReplaceDecoder = struct {
    pattern: []const u8,
    content: []const u8,

    pub fn decode(self: ReplaceDecoder, allocator: std.mem.Allocator, text: []const u8) ![]const u8 {
        return replaceAll(allocator, text, self.pattern, self.content);
    }

    pub fn deinit(self: *ReplaceDecoder, allocator: std.mem.Allocator) void {
        allocator.free(self.pattern);
        allocator.free(self.content);
    }
};

pub const FuseDecoder = struct {
    pub fn decode(_: FuseDecoder, allocator: std.mem.Allocator, text: []const u8) ![]const u8 {
        return try allocator.dupe(u8, text);
    }
};

pub const StripDecoder = struct {
    content: []const u8,
    start: usize,
    stop: usize,

    pub fn decode(self: StripDecoder, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        if (self.content.len == 0) return try allocator.dupe(u8, text);
        var slice = text;
        var stripped_start: usize = 0;
        while (stripped_start < self.start and std.mem.startsWith(u8, slice, self.content)) {
            slice = slice[self.content.len..];
            stripped_start += 1;
        }
        var stripped_stop: usize = 0;
        while (stripped_stop < self.stop and std.mem.endsWith(u8, slice, self.content)) {
            slice = slice[0 .. slice.len - self.content.len];
            stripped_stop += 1;
        }
        return try allocator.dupe(u8, slice);
    }

    pub fn deinit(self: *StripDecoder, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
    }
};

// ============================================================================
// Normalizer types
// ============================================================================

pub const Normalizer = union(enum) {
    none,
    prepend: PrependNormalizer,
    replace: ReplaceNormalizer,
    sequence: SequenceNormalizer,

    pub fn normalize(self: Normalizer, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        switch (self) {
            .none => return try allocator.dupe(u8, text),
            .prepend => |p| return p.normalize(allocator, text),
            .replace => |r| return r.normalize(allocator, text),
            .sequence => |s| return s.normalize(allocator, text),
        }
    }

    pub fn deinit(self: *Normalizer, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .none => {},
            .prepend => |*p| p.deinit(allocator),
            .replace => |*r| r.deinit(allocator),
            .sequence => |*s| s.deinit(allocator),
        }
    }
};

pub const PrependNormalizer = struct {
    prepend: []const u8,

    pub fn normalize(self: PrependNormalizer, allocator: std.mem.Allocator, text: []const u8) ![]const u8 {
        const result = try allocator.alloc(u8, self.prepend.len + text.len);
        @memcpy(result[0..self.prepend.len], self.prepend);
        @memcpy(result[self.prepend.len..], text);
        return result;
    }

    pub fn deinit(self: *PrependNormalizer, allocator: std.mem.Allocator) void {
        allocator.free(self.prepend);
    }
};

pub const ReplaceNormalizer = struct {
    pattern: []const u8,
    content: []const u8,

    pub fn normalize(self: ReplaceNormalizer, allocator: std.mem.Allocator, text: []const u8) ![]const u8 {
        return replaceAll(allocator, text, self.pattern, self.content);
    }

    pub fn deinit(self: *ReplaceNormalizer, allocator: std.mem.Allocator) void {
        allocator.free(self.pattern);
        allocator.free(self.content);
    }
};

pub const SequenceNormalizer = struct {
    normalizers: []Normalizer,

    pub fn normalize(self: SequenceNormalizer, allocator: std.mem.Allocator, text: []const u8) error{OutOfMemory}![]const u8 {
        var current: []const u8 = try allocator.dupe(u8, text);
        errdefer allocator.free(current);

        for (self.normalizers) |norm| {
            const next = try norm.normalize(allocator, current);
            allocator.free(current);
            current = next;
        }

        return current;
    }

    pub fn deinit(self: *SequenceNormalizer, allocator: std.mem.Allocator) void {
        for (self.normalizers) |*n| {
            n.deinit(allocator);
        }
        allocator.free(self.normalizers);
    }
};

// ============================================================================
// AddedToken
// ============================================================================

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    special: bool,

    pub fn deinit(self: *AddedToken, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
    }
};

test "o200k_word: digit groups of three, case splits and trailing slash" {
    const cases = [_]struct { text: []const u8, first: []const u8 }{
        .{ .text = "0012345678", .first = "001" },
        .{ .text = "camelCase", .first = "camel" },
        .{ .text = "HTTPServer x", .first = "HTTPServer" },
        .{ .text = "ABC def", .first = "ABC" },
        .{ .text = " don't", .first = " don't" },
        .{ .text = "\":18", .first = "\":" },
        .{ .text = " //\nx", .first = " //\n" },
    };
    for (cases) |c| {
        const m = matchPattern(.o200k_word, c.text);
        try std.testing.expectEqualStrings(c.first, c.text[m.start..m.end]);
    }
}

test "Split.splitBorrowing MergedWithPrevious stays isolated per segment" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const sp = Split{
        .pattern = .{ .literal_string = "," },
        .behavior = .merged_with_previous,
        .invert = false,
    };
    var out = std.ArrayList([]const u8).empty;
    try sp.splitBorrowing(a, "abc", &out);
    try sp.splitBorrowing(a, ",def,,g", &out);

    try std.testing.expectEqual(@as(usize, 4), out.items.len);
    try std.testing.expectEqualStrings("abc", out.items[0]);
    try std.testing.expectEqualStrings(",", out.items[1]);
    try std.testing.expectEqualStrings("def,,", out.items[2]);
    try std.testing.expectEqualStrings("g", out.items[3]);
}

test "StripDecoder only strips matching content and preserves UTF-8" {
    const allocator = std.testing.allocator;
    const dec = StripDecoder{ .content = " ", .start = 1, .stop = 1 };

    const s1 = try dec.decode(allocator, " 你好 ");
    defer allocator.free(s1);
    try std.testing.expectEqualStrings("你好", s1);

    const s2 = try dec.decode(allocator, "你好");
    defer allocator.free(s2);
    try std.testing.expectEqualStrings("你好", s2);

    const s3 = try dec.decode(allocator, "  hi  ");
    defer allocator.free(s3);
    try std.testing.expectEqualStrings(" hi ", s3);
}
