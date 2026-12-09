/// Minimal zero-dependency terminal UI helpers for interactive CLI flows
/// (`dmlx setup`). Uses POSIX termios raw mode for arrow-key single/multi
/// selection and gracefully falls back to plain text when stderr is not a TTY
/// or `NO_COLOR` is set.
const std = @import("std");
const posix = std.posix;

pub const Option = struct {
    label: []const u8,
    detail: []const u8 = "",
    badge: []const u8 = "",
};

pub fn useColor() bool {
    if (std.c.getenv("NO_COLOR") != null) return false;
    return std.c.isatty(2) != 0;
}

pub fn cBold() []const u8 {
    return if (useColor()) "\x1b[1m" else "";
}

pub fn cDim() []const u8 {
    return if (useColor()) "\x1b[2m" else "";
}

pub fn cGreen() []const u8 {
    return if (useColor()) "\x1b[32m" else "";
}

pub fn cAmber() []const u8 {
    return if (useColor()) "\x1b[33m" else "";
}

pub fn cCyan() []const u8 {
    return if (useColor()) "\x1b[36m" else "";
}

pub fn cRed() []const u8 {
    return if (useColor()) "\x1b[31m" else "";
}

pub fn cReset() []const u8 {
    return if (useColor()) "\x1b[0m" else "";
}

const Key = enum {
    up,
    down,
    enter,
    space,
    toggle_all,
    cancel,
    digit,
    other,
};

const KeyEvent = struct {
    kind: Key,
    digit_val: usize = 0,
};

fn readKey() KeyEvent {
    var b: [1]u8 = undefined;
    const n = posix.read(0, &b) catch return .{ .kind = .cancel };
    if (n == 0) return .{ .kind = .cancel };
    return switch (b[0]) {
        3 => .{ .kind = .cancel }, // Ctrl+C
        'q', 'Q' => .{ .kind = .cancel },
        '\r', '\n' => .{ .kind = .enter },
        ' ' => .{ .kind = .space },
        'x', 'X' => .{ .kind = .space },
        'a', 'A' => .{ .kind = .toggle_all },
        'k', 'K' => .{ .kind = .up },
        'j', 'J' => .{ .kind = .down },
        '1'...'9' => .{ .kind = .digit, .digit_val = b[0] - '1' },
        0x1b => blk: {
            var seq: [2]u8 = undefined;
            const n1 = posix.read(0, seq[0..1]) catch break :blk .{ .kind = .cancel };
            if (n1 == 0) break :blk .{ .kind = .cancel };
            if (seq[0] != '[') break :blk .{ .kind = .other };
            const n2 = posix.read(0, seq[1..2]) catch break :blk .{ .kind = .other };
            if (n2 == 0) break :blk .{ .kind = .other };
            break :blk switch (seq[1]) {
                'A' => .{ .kind = .up },
                'B' => .{ .kind = .down },
                'C', 'D' => .{ .kind = .space },
                else => .{ .kind = .other },
            };
        },
        else => .{ .kind = .other },
    };
}

const RawGuard = struct {
    orig: posix.termios,
    active: bool,

    fn enter() RawGuard {
        const orig = posix.tcgetattr(0) catch return .{ .orig = undefined, .active = false };
        var raw = orig;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.cc[@intFromEnum(posix.V.MIN)] = 1;
        raw.cc[@intFromEnum(posix.V.TIME)] = 0;
        // Flush any unread trailing bytes (e.g. \n after \r from a prior prompt)
        // so the next interactive menu never auto-confirms spuriously.
        posix.tcsetattr(0, .FLUSH, raw) catch return .{ .orig = orig, .active = false };
        return .{ .orig = orig, .active = true };
    }

    fn leave(self: *const RawGuard) void {
        if (!self.active) return;
        posix.tcsetattr(0, .NOW, self.orig) catch |err| {
            std.log.warn("failed to restore terminal attributes: {}", .{err});
        };
    }
};

const Winsize = extern struct {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
};

extern "c" fn ioctl(fd: c_int, request: c_ulong, ...) c_int;

/// Query stderr terminal column width via TIOCGWINSZ (macOS = 0x40087468).
/// Falls back to 72 columns when unknown so rows never soft-wrap and corrupt
/// cursor-up redraw math in narrow split panes.
fn termCols() usize {
    const tiocgwinsz_macos: c_ulong = 0x40087468;
    var ws: Winsize = .{ .ws_row = 0, .ws_col = 0, .ws_xpixel = 0, .ws_ypixel = 0 };
    if (ioctl(2, tiocgwinsz_macos, &ws) == 0 and ws.ws_col >= 24) {
        return ws.ws_col;
    }
    return 72;
}

/// Print `s` clipped to at most `max_cols` ASCII/UTF-8 display columns so a
/// single menu row can never wrap onto a second terminal line.
fn printClipped(s: []const u8, max_cols: usize) usize {
    var cols: usize = 0;
    var i: usize = 0;
    while (i < s.len and cols < max_cols) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const end = @min(i + n, s.len);
        const cp = std.unicode.utf8Decode(s[i..end]) catch 0x3f;
        const w: usize = if (cp >= 0x1100 and (cp <= 0x115F or (cp >= 0x2E80 and cp <= 0x9FFF) or (cp >= 0xAC00 and cp <= 0xD7A3) or (cp >= 0xFF01 and cp <= 0xFF60))) 2 else 1;
        if (cols + w > max_cols) break;
        std.debug.print("{s}", .{s[i..end]});
        cols += w;
        i = end;
    }
    return cols;
}

/// Interactive arrow-key single-select menu. Returns null on cancel (Ctrl+C / q).
/// `done_label` is printed in the collapsed confirmation line (`✓ <done_label>: <choice>`).
pub fn selectOne(title: []const u8, done_label: []const u8, options: []const Option, default_idx: usize) ?usize {
    if (options.len == 0) return null;
    if (std.c.isatty(0) == 0 or std.c.isatty(2) == 0) return @min(default_idx, options.len - 1);

    var cur: usize = @min(default_idx, options.len - 1);
    const guard = RawGuard.enter();
    defer guard.leave();

    std.debug.print("\x1b[?25l", .{}); // hide cursor
    defer std.debug.print("\x1b[?25h", .{}); // restore cursor

    var max_lbl: usize = 0;
    for (options) |opt| max_lbl = @max(max_lbl, opt.label.len);
    const lbl_col_w = @min(max_lbl + 2, 32);

    var drawn = false;
    const total_lines = options.len + 2; // header + items + hint

    while (true) {
        const cols = termCols();
        const max_row = if (cols > 2) cols - 2 else 20;
        if (drawn) {
            std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
        }
        drawn = true;

        std.debug.print("\x1b[2K{s}", .{cBold()});
        _ = printClipped(title, max_row);
        std.debug.print("{s}\n", .{cReset()});

        for (options, 0..) |opt, idx| {
            const active = idx == cur;
            const ptr = if (active) ">" else " ";
            const ptr_col = if (active) cCyan() else "";
            const lbl_col = if (active) cBold() else "";
            std.debug.print("\x1b[2K  {s}{s}{s} {s}", .{ ptr_col, ptr, cReset(), lbl_col });
            var used: usize = 4;
            const lbl_max = @min(lbl_col_w, if (max_row > used) max_row - used else 0);
            const wrote_lbl = printClipped(opt.label, lbl_max);
            used += wrote_lbl;
            std.debug.print("{s}", .{cReset()});
            if (wrote_lbl < lbl_col_w and used < max_row) {
                const pad = @min(lbl_col_w - wrote_lbl, max_row - used);
                for (0..pad) |_| std.debug.print(" ", .{});
                used += pad;
            }
            if (opt.badge.len > 0 and used + 2 < max_row) {
                std.debug.print(" {s}", .{cGreen()});
                used += 1 + printClipped(opt.badge, max_row - used - 1);
                std.debug.print("{s}", .{cReset()});
            }
            if (opt.detail.len > 0 and used + 3 < max_row) {
                std.debug.print("  {s}", .{cDim()});
                _ = printClipped(opt.detail, max_row - used - 2);
                std.debug.print("{s}", .{cReset()});
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("\x1b[2K  {s}", .{cDim()});
        _ = printClipped("↑/↓ move · Enter select · q cancel", if (max_row > 2) max_row - 2 else 10);
        std.debug.print("{s}\n", .{cReset()});

        const ev = readKey();
        switch (ev.kind) {
            .up => cur = if (cur == 0) options.len - 1 else cur - 1,
            .down => cur = (cur + 1) % options.len,
            .digit => if (ev.digit_val < options.len) {
                cur = ev.digit_val;
            },
            .enter => {
                std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
                std.debug.print("  {s}✓{s} {s}: {s}{s}{s}\n", .{
                    cGreen(), cReset(), done_label, cBold(), options[cur].label, cReset(),
                });
                return cur;
            },
            .cancel => {
                std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
                return null;
            },
            else => {},
        }
    }
}

/// Interactive checkbox multi-select menu (`Space` toggles, `a` toggles all,
/// `Enter` confirms). Mutates `checked` in place; returns false on cancel.
pub fn selectMany(title: []const u8, options: []const Option, checked: []bool) bool {
    if (options.len == 0) return true;
    if (std.c.isatty(0) == 0 or std.c.isatty(2) == 0) return true;

    var cur: usize = 0;
    const guard = RawGuard.enter();
    defer guard.leave();

    std.debug.print("\x1b[?25l", .{});
    defer std.debug.print("\x1b[?25h", .{});

    var drawn = false;
    const total_lines = options.len + 2;

    while (true) {
        const cols = termCols();
        const max_row = if (cols > 2) cols - 2 else 20;
        if (drawn) {
            std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
        }
        drawn = true;

        std.debug.print("\x1b[2K{s}", .{cBold()});
        _ = printClipped(title, max_row);
        std.debug.print("{s}\n", .{cReset()});

        for (options, 0..) |opt, idx| {
            const active = idx == cur;
            const ptr = if (active) ">" else " ";
            const box = if (checked[idx]) "[x]" else "[ ]";
            const box_col = if (checked[idx]) cGreen() else cDim();
            const lbl_col = if (active) cBold() else "";
            std.debug.print("\x1b[2K  {s}{s}{s} {s}{s}{s} {s}", .{
                if (active) cCyan() else "",
                ptr,
                cReset(),
                box_col,
                box,
                cReset(),
                lbl_col,
            });
            var used: usize = 8;
            const wrote_lbl = printClipped(opt.label, @min(13, if (max_row > used) max_row - used else 0));
            used += wrote_lbl;
            std.debug.print("{s}", .{cReset()});
            if (wrote_lbl < 13 and used < max_row) {
                const pad = @min(13 - wrote_lbl, max_row - used);
                for (0..pad) |_| std.debug.print(" ", .{});
                used += pad;
            }
            if (opt.detail.len > 0 and used + 3 < max_row) {
                std.debug.print("  {s}", .{cDim()});
                _ = printClipped(opt.detail, max_row - used - 2);
                std.debug.print("{s}", .{cReset()});
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("\x1b[2K  {s}", .{cDim()});
        _ = printClipped("↑/↓ move · Space toggle · a all · Enter apply · q skip", if (max_row > 2) max_row - 2 else 10);
        std.debug.print("{s}\n", .{cReset()});

        const ev = readKey();
        switch (ev.kind) {
            .up => cur = if (cur == 0) options.len - 1 else cur - 1,
            .down => cur = (cur + 1) % options.len,
            .space => checked[cur] = !checked[cur],
            .toggle_all => {
                var all_on = true;
                for (checked) |v| {
                    if (!v) {
                        all_on = false;
                        break;
                    }
                }
                for (checked) |*v| v.* = !all_on;
            },
            .enter => {
                std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
                return true;
            },
            .cancel => {
                std.debug.print("\x1b[{d}A\r\x1b[J", .{total_lines});
                return false;
            },
            else => {},
        }
    }
}
