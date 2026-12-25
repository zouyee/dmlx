// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

/// Chat template formatting for conversational LLMs.
///
/// Supports common formats:
/// - DeepSeek (V2/V3/V4): system + <|User|>user<|Assistant|>assistant<|end▁of▁sentence|>
/// - ChatML: <|im_start|>system/ user/ assistant<|im_end|>
/// - Llama-3: <|start_header_id|>system/ user/ assistant<|end_header_id|>\n\ncontent<|eot_id|>
const std = @import("std");

pub const ChatMessage = struct {
    role: []const u8, // "system", "user", "assistant"
    content: []const u8,
    has_vision: bool = false,
    /// Inkling: tool name for role=tool headers.
    name: []const u8 = "",
    /// Inkling: prior assistant thinking, rendered as a content_thinking block.
    reasoning_content: []const u8 = "",
    /// Inkling: pre-rendered native invoke blocks for prior assistant calls.
    tool_calls: []const u8 = "",
};

pub const ChatTemplateType = enum {
    deepseek,
    chatml,
    qwen4,
    llama3,
    glm,
    inkling,
    muse_glimmer,
    gemma4,
    raw, // No formatting, just concatenate messages

    pub fn fromString(name: []const u8) ChatTemplateType {
        if (std.mem.eql(u8, name, "deepseek")) return .deepseek;
        if (std.mem.eql(u8, name, "chatml")) return .chatml;
        if (std.mem.eql(u8, name, "qwen4")) return .qwen4;
        if (std.mem.eql(u8, name, "llama3")) return .llama3;
        if (std.mem.eql(u8, name, "glm")) return .glm;
        if (std.mem.eql(u8, name, "inkling")) return .inkling;
        if (std.mem.eql(u8, name, "muse_glimmer")) return .muse_glimmer;
        if (std.mem.eql(u8, name, "gemma4")) return .gemma4;
        return .raw;
    }
};

pub const ChatTemplate = struct {
    allocator: std.mem.Allocator,
    template_type: ChatTemplateType,
    bos_token: []const u8,
    eos_token: []const u8,
    /// DeepSeek: 'chat' (non-thinking) or 'thinking' (model reasons before answering)
    thinking_mode: []const u8 = "chat",
    /// Qwen ChatML: when true, the generation prompt appends an EMPTY think
    /// block (`<think>\n\n</think>\n\n`), matching the HF chat template's
    /// `enable_thinking=false` branch (chat_template.jinja:165) — omlx's
    /// default (`thinking_budget_enabled: false`). Without it the bare
    /// `<|im_start|>assistant\n` prompt lets the model free-think, which
    /// generates different (longer) content than engines that honor
    /// enable_thinking=false and confounds decode-rate comparisons.
    empty_think: bool = false,
    /// Non-thinking ChatML models (e.g. Qwen3-Omni-Instruct): omit `<think>`
    /// tags and reasoning system prompts altogether.
    plain_chatml: bool = false,
    /// Qwen ChatML reasoning effort: "xhigh" (default), "medium", or "low",
    /// mirroring chat_template.jinja:47-56. Only xhigh and low emit the
    /// system-block instructions; medium emits none. Ignored when
    /// `empty_think` is set (the jinja's enable_thinking=false branch drops
    /// the reasoning system block entirely).
    reasoning_effort: []const u8 = "xhigh",

    pub fn init(allocator: std.mem.Allocator, template_type: ChatTemplateType) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = template_type,
            .bos_token = "",
            .eos_token = "",
        };
    }

    pub fn initDeepSeek(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .deepseek,
            .bos_token = "<｜begin▁of▁sentence｜>",
            .eos_token = "<｜end▁of▁sentence｜>",
            .thinking_mode = "chat",
        };
    }

    pub fn initChatML(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .chatml,
            .bos_token = "",
            .eos_token = "<|im_end|>",
        };
    }

    pub fn initQwen4(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .qwen4,
            .bos_token = "",
            .eos_token = "<|im_end|>",
            .reasoning_effort = "high",
        };
    }

    pub fn initLlama3(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .llama3,
            .bos_token = "<|begin_of_text|>",
            .eos_token = "<|eot_id|>",
        };
    }

    pub fn initGlm(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .glm,
            .bos_token = "[gMASK]<sop>",
            .eos_token = "<|endoftext|>",
        };
    }

    pub fn initInkling(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .inkling,
            .bos_token = "",
            .eos_token = "<|end_message|>",
        };
    }

    pub fn initMuseGlimmer(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .muse_glimmer,
            .bos_token = "<|begin_of_text|>",
            .eos_token = "<|eot|>",
            .reasoning_effort = "xhigh",
        };
    }

    pub fn initGemma4(allocator: std.mem.Allocator) ChatTemplate {
        return .{
            .allocator = allocator,
            .template_type = .gemma4,
            .bos_token = "<bos>",
            .eos_token = "<turn|>",
            .reasoning_effort = "high",
        };
    }

    /// Resolve the default `ChatTemplate` for a model's architecture name and `config.json`.
    pub fn fromModelConfig(allocator: std.mem.Allocator, arch_name: []const u8, config_content: []const u8) ChatTemplate {
        if (std.mem.eql(u8, arch_name, "DeepseekV4ForCausalLM")) return initDeepSeek(allocator);
        if (std.mem.indexOf(u8, config_content, "\"glm5_next\"") != null) return initGlm(allocator);
        if (std.mem.eql(u8, arch_name, "Qwen4MoeForConditionalGeneration")) return initQwen4(allocator);
        if (std.mem.eql(u8, arch_name, "Qwen3OmniMoeForConditionalGeneration")) {
            var tpl = initChatML(allocator);
            tpl.plain_chatml = true;
            return tpl;
        }
        if (std.mem.indexOf(u8, config_content, "\"qwen3_5\"") != null) return initChatML(allocator);
        if (std.mem.eql(u8, arch_name, "Inkling2LoopForConditionalGeneration")) return initInkling(allocator);
        if (std.mem.eql(u8, arch_name, "MuseGlimmerForConditionalGeneration") or
            std.mem.eql(u8, arch_name, "MuseGlimmerForCausalLM"))
        {
            return initMuseGlimmer(allocator);
        }
        if (std.mem.eql(u8, arch_name, "Gemma4ForConditionalGeneration") or
            std.mem.eql(u8, arch_name, "Gemma4ForCausalLM") or
            std.mem.indexOf(u8, config_content, "\"gemma4\"") != null)
        {
            return initGemma4(allocator);
        }
        return initDeepSeek(allocator);
    }

    /// Apply chat template to a list of messages.
    /// Returns allocated string that caller must free.
    pub fn apply(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool) ![]const u8 {
        return self.applyWithEffort(messages, add_generation_prompt, null);
    }

    /// Same as apply, with a per-request reasoning effort (Inkling only;
    /// other templates use their configured setting).
    pub fn applyWithEffort(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, reasoning_effort: ?[]const u8) ![]const u8 {
        return self.applyWithOptions(messages, add_generation_prompt, reasoning_effort, null);
    }

    /// Same as applyWithEffort, plus a per-request thinking override (HF
    /// `chat_template_kwargs.enable_thinking`): `empty_think_override` wins
    /// over the server-wide `empty_think` default when non-null. ChatML only.
    pub fn applyWithOptions(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, reasoning_effort: ?[]const u8, empty_think_override: ?bool) ![]const u8 {
        var result = std.ArrayList(u8).empty;
        errdefer result.deinit(self.allocator);

        switch (self.template_type) {
            .deepseek => try self.applyDeepSeek(messages, add_generation_prompt, &result),
            .chatml => try self.applyChatML(messages, add_generation_prompt, empty_think_override orelse self.empty_think, &result),
            .qwen4 => try self.applyQwen4(messages, add_generation_prompt, reasoning_effort, empty_think_override orelse self.empty_think, &result),
            .llama3 => try self.applyLlama3(messages, add_generation_prompt, &result),
            .glm => try self.applyGlm(messages, add_generation_prompt, &result),
            .inkling => try self.applyInkling(messages, add_generation_prompt, reasoning_effort, &result),
            .muse_glimmer => try self.applyMuseGlimmer(messages, add_generation_prompt, reasoning_effort, empty_think_override orelse self.empty_think, &result),
            .gemma4 => try self.applyGemma4(messages, add_generation_prompt, reasoning_effort, empty_think_override orelse self.empty_think, &result),
            .raw => try self.applyRaw(messages, add_generation_prompt, &result),
        }

        return result.toOwnedSlice(self.allocator);
    }

    fn applyDeepSeek(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, result: *std.ArrayList(u8)) !void {
        // Matches official chat_template.jinja from DeepSeek-V4-Flash-4bit:
        // {%- set mode = thinking_mode|default('chat') -%}
        // User msg: <｜User｜>content<｜Assistant｜>
        //   - last+thinking: <think>
        //   - else: </think>
        // Assistant msg: reasoning(if thinking) + </think> + content + <eos>
        // add_generation_prompt: only when messages[-1].role != 'user' → <Assistant|></think>
        const is_thinking = std.mem.eql(u8, self.thinking_mode, "thinking");

        try result.appendSlice(self.allocator, self.bos_token);

        for (messages, 0..) |msg, idx| {
            const is_last = idx == messages.len - 1;

            if (std.mem.eql(u8, msg.role, "system")) {
                try result.appendSlice(self.allocator, msg.content);
            } else if (std.mem.eql(u8, msg.role, "user")) {
                try result.appendSlice(self.allocator, "<｜User｜>");
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, "<｜Assistant｜>");
                // Add thinking or non-thinking marker
                if (is_last and is_thinking) {
                    try result.appendSlice(self.allocator, "<think>");
                } else {
                    try result.appendSlice(self.allocator, "</think>");
                }
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                // Assistant: content may include thinking; we just append content + eos
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, self.eos_token);
            }
        }

        // add_generation_prompt: only when last message is NOT user
        if (add_generation_prompt and messages.len > 0 and !std.mem.eql(u8, messages[messages.len - 1].role, "user")) {
            try result.appendSlice(self.allocator, "<｜Assistant｜></think>");
        }
    }

    pub const chatml_reasoning_xhigh = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    pub const chatml_reasoning_low = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

    /// Normalizes Qwen4 reasoning effort (`xhigh|high|low|off`) with standard
    /// aliases (`medium->high`, `max->xhigh`, `minimal->low`, `none->off`).
    pub fn qwen4EffortLevel(raw: ?[]const u8, empty_think: bool) []const u8 {
        if (empty_think) return "off";
        const s = raw orelse return "high";
        if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return "xhigh";
        if (std.mem.eql(u8, s, "high") or std.mem.eql(u8, s, "medium")) return "high";
        if (std.mem.eql(u8, s, "low") or std.mem.eql(u8, s, "minimal")) return "low";
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return "off";
        return "high";
    }

    /// Qwen4 chat_template.jinja format:
    /// - Leading `<|im_start|>system\nReasoning effort is set to {effort}.` (+ optional `# Tools`) + `<|im_end|>\n`
    /// - `developer` mapped to `system`; `tool` rendered as `<|im_start|>tool\n{content}\n<|im_end|>\n`
    /// - Historical `assistant` turns include `<think>{reasoning}</think>{content}`
    /// - Generation prompt: `<|im_start|>assistant\n<think>` (+ `</think>` when `off`)
    fn applyQwen4(
        self: *ChatTemplate,
        messages: []const ChatMessage,
        add_generation_prompt: bool,
        reasoning_effort: ?[]const u8,
        empty_think: bool,
        result: *std.ArrayList(u8),
    ) !void {
        const effort = qwen4EffortLevel(reasoning_effort orelse self.reasoning_effort, empty_think);
        try result.appendSlice(self.allocator, "<|im_start|>system\nReasoning effort is set to ");
        try result.appendSlice(self.allocator, effort);
        try result.appendSlice(self.allocator, ".");

        // If the first system message is an injected tools block (`# Tools\n...`),
        // fold it into the leading system block to match chat_template.jinja:121-125.
        var start_idx: usize = 0;
        if (messages.len > 0 and std.mem.eql(u8, messages[0].role, "system") and
            std.mem.startsWith(u8, messages[0].content, "# Tools\n"))
        {
            try result.appendSlice(self.allocator, "\n\n");
            try result.appendSlice(self.allocator, messages[0].content);
            start_idx = 1;
        }
        try result.appendSlice(self.allocator, "<|im_end|>\n");

        for (messages[start_idx..]) |msg| {
            const role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
            if (std.mem.eql(u8, role, "assistant")) {
                const reasoning = std.mem.trim(u8, msg.reasoning_content, " \t\n\r");
                const content = std.mem.trim(u8, msg.content, " \t\n\r");
                try result.appendSlice(self.allocator, "<|im_start|>assistant\n");
                if (std.mem.startsWith(u8, content, "<think>")) {
                    // Caller already embedded `<think>...</think>` inside content.
                    try result.appendSlice(self.allocator, content);
                } else {
                    try result.appendSlice(self.allocator, "<think>");
                    if (reasoning.len > 0) {
                        try result.appendSlice(self.allocator, reasoning);
                    }
                    try result.appendSlice(self.allocator, "</think>");
                    try result.appendSlice(self.allocator, content);
                }
                if (msg.tool_calls.len > 0) {
                    try result.appendSlice(self.allocator, msg.tool_calls);
                }
                try result.appendSlice(self.allocator, "<|im_end|>\n");
            } else if (std.mem.eql(u8, role, "tool")) {
                try result.appendSlice(self.allocator, "<|im_start|>tool\n");
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, "\n<|im_end|>\n");
            } else {
                try result.appendSlice(self.allocator, "<|im_start|>");
                try result.appendSlice(self.allocator, role);
                try result.appendSlice(self.allocator, "\n");
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, "<|im_end|>\n");
            }
        }

        if (add_generation_prompt) {
            try result.appendSlice(self.allocator, "<|im_start|>assistant\n<think>");
            if (std.mem.eql(u8, effort, "off")) {
                try result.appendSlice(self.allocator, "</think>");
            }
        }
    }

    fn applyChatML(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, empty_think: bool, result: *std.ArrayList(u8)) !void {
        // Qwen3.5 chat_template.jinja parity (no-tools, text-only path).
        //
        // Thinking ON (the HF default, enable_thinking undefined/true): a
        // system block carries the reasoning-effort instructions — merged
        // with the caller's leading system message when one is present —
        // and the generation prompt opens "<think>\n". empty_think maps to
        // the jinja's enable_thinking=false branch: no reasoning system
        // block and an empty think block in the generation prompt.
        //
        // Before 2026-11-02 this produced NEITHER the default system prompt
        // NOR the think block, diverging from what HF/omlx send by default
        // (and silently benching different content — see the close-decode-gap
        // plan's 2026-11-02 content-mismatch entry).
        var start: usize = 0;
        if (!self.plain_chatml and !empty_think) {
            const instructions: ?[]const u8 = if (std.mem.eql(u8, self.reasoning_effort, "xhigh"))
                chatml_reasoning_xhigh
            else if (std.mem.eql(u8, self.reasoning_effort, "low"))
                chatml_reasoning_low
            else
                null; // "medium" (and anything else) emits no instructions
            const sys_content: ?[]const u8 = blk: {
                if (messages.len == 0 or !std.mem.eql(u8, messages[0].role, "system")) break :blk null;
                const trimmed = std.mem.trim(u8, messages[0].content, " \t\n\r");
                break :blk if (trimmed.len > 0) trimmed else null;
            };
            if (sys_content != null or instructions != null) {
                try result.appendSlice(self.allocator, "<|im_start|>system\n");
                if (instructions) |ins| {
                    try result.appendSlice(self.allocator, ins);
                    if (sys_content != null) try result.appendSlice(self.allocator, "\n\n");
                }
                if (sys_content) |sc| try result.appendSlice(self.allocator, sc);
                try result.appendSlice(self.allocator, "<|im_end|>\n");
            }
            // The leading system message is consumed by the merge above even
            // when its content is empty (the jinja emits nothing for it).
            if (messages.len > 0 and std.mem.eql(u8, messages[0].role, "system")) start = 1;
        }
        for (messages[start..]) |msg| {
            try result.appendSlice(self.allocator, "<|im_start|>");
            try result.appendSlice(self.allocator, msg.role);
            try result.appendSlice(self.allocator, "\n");
            // Historical assistant turns carry an (empty, since our message
            // type has no reasoning_content field) think block before the
            // content — jinja lines 116-117, preserve_thinking default true,
            // independent of enable_thinking.
            if (!self.plain_chatml and std.mem.eql(u8, msg.role, "assistant")) {
                try result.appendSlice(self.allocator, "<think>\n\n</think>\n\n");
            }
            try result.appendSlice(self.allocator, msg.content);
            try result.appendSlice(self.allocator, "<|im_end|>\n");
        }

        if (add_generation_prompt) {
            try result.appendSlice(self.allocator, "<|im_start|>assistant\n");
            if (!self.plain_chatml) {
                if (empty_think) {
                    try result.appendSlice(self.allocator, "<think>\n\n</think>\n\n");
                } else {
                    try result.appendSlice(self.allocator, "<think>\n");
                }
            }
        }
    }

    fn applyLlama3(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, result: *std.ArrayList(u8)) !void {
        // Llama-3 format:
        // <|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>
        // <|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>
        // <|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>
        try result.appendSlice(self.allocator, self.bos_token);

        for (messages) |msg| {
            try result.appendSlice(self.allocator, "<|start_header_id|>");
            try result.appendSlice(self.allocator, msg.role);
            try result.appendSlice(self.allocator, "<|end_header_id|>\n\n");
            try result.appendSlice(self.allocator, msg.content);
            try result.appendSlice(self.allocator, self.eos_token);
        }

        if (add_generation_prompt) {
            try result.appendSlice(self.allocator, "<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
    }

    fn applyGlm(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, result: *std.ArrayList(u8)) !void {
        // Matches GLM-5.x chat_template.jinja (no tools, no reasoning params,
        // pure conversation path):
        //   [gMASK]<sop><|system|>Reasoning Effort: Max
        //   system:    <|system|>{content}
        //   user:      <|user|>{content}
        //   assistant: <|assistant|><think></think>{content}
        //   generation prompt: <|assistant|><think>
        // reasoning_effort undefined in jinja defaults to 'max', so the
        // "Reasoning Effort: Max" system block is unconditional.
        try result.appendSlice(self.allocator, self.bos_token);
        try result.appendSlice(self.allocator, "<|system|>Reasoning Effort: Max");

        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "system")) {
                try result.appendSlice(self.allocator, "<|system|>");
                try result.appendSlice(self.allocator, msg.content);
            } else if (std.mem.eql(u8, msg.role, "user")) {
                try result.appendSlice(self.allocator, "<|user|>");
                try result.appendSlice(self.allocator, msg.content);
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                try result.appendSlice(self.allocator, "<|assistant|><think></think>");
                try result.appendSlice(self.allocator, std.mem.trim(u8, msg.content, " \n\t\r"));
            }
        }

        if (add_generation_prompt) {
            try result.appendSlice(self.allocator, "<|assistant|><think>");
        }
    }

    /// Inkling `effort_map` (chat_template.jinja); the level prints the way
    /// jinja prints the float, with 0.0 shown as "0".
    pub fn inklingEffortLevel(effort: []const u8) ?[]const u8 {
        const map = [_][2][]const u8{
            .{ "none", "0" },   .{ "minimal", "0.1" }, .{ "low", "0.2" },  .{ "medium", "0.7" },
            .{ "high", "0.9" }, .{ "xhigh", "0.99" },  .{ "max", "0.99" },
        };
        const key = std.mem.trim(u8, effort, " \t\r\n");
        for (map) |e| if (std.mem.eql(u8, key, e[0])) return e[1];
        return null;
    }

    fn applyInkling(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, reasoning_effort: ?[]const u8, result: *std.ArrayList(u8)) !void {
        _ = add_generation_prompt;
        const level = if (reasoning_effort) |e| inklingEffortLevel(e) orelse return error.InvalidReasoningEffort else "0.9";
        var effort_emitted = false;
        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "tool_declare")) {
                try result.appendSlice(self.allocator, "<|message_system|>tool_declare<|content_xml|>");
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, "<|end_message|>");
                continue;
            }
            if (!effort_emitted and !std.mem.eql(u8, msg.role, "system")) {
                try appendInklingEffort(self.allocator, result, level);
                effort_emitted = true;
            }
            const is_assistant = std.mem.eql(u8, msg.role, "assistant");
            const role_token = if (std.mem.eql(u8, msg.role, "system"))
                "<|message_system|>"
            else if (is_assistant)
                "<|message_model|>"
            else if (std.mem.eql(u8, msg.role, "tool"))
                "<|message_tool|>"
            else
                "<|message_user|>";
            const role = if (msg.name.len > 0 and !std.mem.eql(u8, msg.role, "system") and !std.mem.eql(u8, msg.role, "user"))
                try std.fmt.allocPrint(self.allocator, "{s}{s}", .{ role_token, msg.name })
            else
                try self.allocator.dupe(u8, role_token);
            defer self.allocator.free(role);
            if (is_assistant and msg.reasoning_content.len > 0) {
                try result.appendSlice(self.allocator, role);
                try result.appendSlice(self.allocator, "<|content_thinking|>");
                try result.appendSlice(self.allocator, msg.reasoning_content);
                try result.appendSlice(self.allocator, "<|end_message|>");
            }
            if (msg.has_vision) {
                if (!std.mem.eql(u8, msg.role, "user")) return error.InklingImageRoleNotSupported;
                var rest = msg.content;
                var found_image = false;
                while (std.mem.indexOf(u8, rest, "<|content_image|>")) |image_at| {
                    found_image = true;
                    if (image_at > 0) {
                        try result.appendSlice(self.allocator, role);
                        try result.appendSlice(self.allocator, "<|content_text|>");
                        try result.appendSlice(self.allocator, rest[0..image_at]);
                        try result.appendSlice(self.allocator, "<|end_message|>");
                    }
                    rest = rest[image_at..];
                    var end = "<|content_image|>".len;
                    while (std.mem.startsWith(u8, rest[end..], "<|unused_200054|>")) {
                        end += "<|unused_200054|>".len;
                    }
                    if (end == "<|content_image|>".len) return error.InvalidInklingImageBlock;
                    try result.appendSlice(self.allocator, role);
                    try result.appendSlice(self.allocator, rest[0..end]);
                    try result.appendSlice(self.allocator, "<|end_message|>");
                    rest = rest[end..];
                }
                if (!found_image) return error.InvalidInklingImageBlock;
                if (rest.len > 0) {
                    try result.appendSlice(self.allocator, role);
                    try result.appendSlice(self.allocator, "<|content_text|>");
                    try result.appendSlice(self.allocator, rest);
                    try result.appendSlice(self.allocator, "<|end_message|>");
                }
            } else if (msg.content.len > 0 or !(is_assistant and (msg.tool_calls.len > 0 or msg.reasoning_content.len > 0))) {
                try result.appendSlice(self.allocator, role);
                try result.appendSlice(self.allocator, "<|content_text|>");
                try result.appendSlice(self.allocator, msg.content);
                try result.appendSlice(self.allocator, "<|end_message|>");
            }
            if (is_assistant) {
                try result.appendSlice(self.allocator, msg.tool_calls);
                try result.appendSlice(self.allocator, "<|content_model_end_sampling|>");
            }
        }
        if (!effort_emitted) try appendInklingEffort(self.allocator, result, level);
    }

    fn appendInklingEffort(allocator: std.mem.Allocator, result: *std.ArrayList(u8), level: []const u8) !void {
        try result.appendSlice(allocator, "<|message_system|><|content_text|>Thinking effort level: ");
        try result.appendSlice(allocator, level);
        try result.appendSlice(allocator, "<|end_message|>");
    }

    /// Map OpenAI reasoning_effort (`none|low|medium|high|xhigh`) to Muse Glimmer 1.5's
    /// numeric `Reasoning strength: N.` (`none/off/low=8`, `medium=32`, `high=256`, `xhigh=512`).
    pub fn museGlimmerStrength(raw: ?[]const u8) []const u8 {
        const s = raw orelse return "512";
        if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off") or
            std.mem.eql(u8, s, "low") or std.mem.eql(u8, s, "minimal")) return "8";
        if (std.mem.eql(u8, s, "medium")) return "32";
        if (std.mem.eql(u8, s, "high")) return "256";
        if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return "512";
        return "512";
    }

    pub fn museThinkingOff(raw_effort: ?[]const u8, empty_think: bool) bool {
        if (empty_think) return true;
        if (raw_effort) |s| {
            return std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off");
        }
        return false;
    }

    /// Trusted media-block special tokens inserted by `vision_prompt.appendImageBlock(.muse_glimmer)`.
    const muse_media_tokens = [_][]const u8{
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
        "<|vid_start|>",
        "<|vid_end|>",
        "<|video|>",
    };

    /// Escape control markers in user text matching `glimmer_1_5/chat_template.jinja`,
    /// while preserving trusted media-block placeholders so vision prompts stay aligned.
    fn appendMuseEscaped(allocator: std.mem.Allocator, result: *std.ArrayList(u8), text: []const u8) !void {
        var i: usize = 0;
        while (i < text.len) {
            if (std.mem.startsWith(u8, text[i..], "<|")) {
                var matched_media: ?[]const u8 = null;
                for (muse_media_tokens) |tok| {
                    if (std.mem.startsWith(u8, text[i..], tok)) {
                        matched_media = tok;
                        break;
                    }
                }
                if (matched_media) |tok| {
                    try result.appendSlice(allocator, tok);
                    i += tok.len;
                } else {
                    try result.appendSlice(allocator, "< |");
                    i += 2;
                }
            } else if (std.mem.startsWith(u8, text[i..], "<image>")) {
                try result.appendSlice(allocator, "< image>");
                i += "<image>".len;
            } else if (std.mem.startsWith(u8, text[i..], "<video>")) {
                try result.appendSlice(allocator, "< video>");
                i += "<video>".len;
            } else {
                try result.append(allocator, text[i]);
                i += 1;
            }
        }
    }

    /// Extract the first function name from `// Function schemas\n{"name": "<name>"...}`
    /// to render `[func_name] (e.g., <name>)` matching `glimmer_1_5/chat_template.jinja`.
    fn extractFirstMuseToolName(sys_text: []const u8) ?[]const u8 {
        const marker = "// Function schemas";
        const base = std.mem.indexOf(u8, sys_text, marker) orelse return null;
        const tail = sys_text[base + marker.len ..];
        const name_key = "\"name\": \"";
        const k = std.mem.indexOf(u8, tail, name_key) orelse return null;
        const start = k + name_key.len;
        const end = std.mem.indexOfScalarPos(u8, tail, start, '"') orelse return null;
        if (end == start) return null;
        return tail[start..end];
    }

    /// Escape control markers in header fields (also flattening CR/LF to spaces).
    fn appendMuseHeaderEscaped(allocator: std.mem.Allocator, result: *std.ArrayList(u8), text: []const u8) !void {
        var tmp = std.ArrayList(u8).empty;
        defer tmp.deinit(allocator);
        try appendMuseEscaped(allocator, &tmp, text);
        for (tmp.items) |ch| {
            try result.append(allocator, if (ch == '\r' or ch == '\n') ' ' else ch);
        }
    }

    /// Escape control markers + XML attribute entities for `<tool_output name="...">`.
    fn appendMuseAttrEscaped(allocator: std.mem.Allocator, result: *std.ArrayList(u8), text: []const u8) !void {
        var tmp = std.ArrayList(u8).empty;
        defer tmp.deinit(allocator);
        try appendMuseHeaderEscaped(allocator, &tmp, text);
        for (tmp.items) |ch| {
            switch (ch) {
                '&' => try result.appendSlice(allocator, "&amp;"),
                '"' => try result.appendSlice(allocator, "&quot;"),
                '\'' => try result.appendSlice(allocator, "&#39;"),
                '<' => try result.appendSlice(allocator, "&lt;"),
                '>' => try result.appendSlice(allocator, "&gt;"),
                else => try result.append(allocator, ch),
            }
        }
    }

    /// Normalize "reasoning effort" case variants to "reasoning strength" matching
    /// `glimmer_1_5/chat_template.jinja`.
    fn appendMuseSystemNormalized(allocator: std.mem.Allocator, result: *std.ArrayList(u8), text: []const u8) !void {
        var escaped = std.ArrayList(u8).empty;
        defer escaped.deinit(allocator);
        try appendMuseEscaped(allocator, &escaped, text);

        const replacements = [_][2][]const u8{
            .{ "Reasoning effort", "Reasoning strength" },
            .{ "Reasoning Effort", "Reasoning Strength" },
            .{ "reasoning effort", "reasoning strength" },
            .{ "REASONING EFFORT", "REASONING STRENGTH" },
        };
        const s = escaped.items;
        var i: usize = 0;
        outer: while (i < s.len) {
            for (replacements) |pair| {
                if (std.mem.startsWith(u8, s[i..], pair[0])) {
                    try result.appendSlice(allocator, pair[1]);
                    i += pair[0].len;
                    continue :outer;
                }
            }
            try result.append(allocator, s[i]);
            i += 1;
        }
    }

    fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
        if (needle.len == 0 or haystack.len < needle.len) return false;
        var i: usize = 0;
        while (i + needle.len <= haystack.len) : (i += 1) {
            if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
        }
        return false;
    }

    /// Muse Glimmer 1.5 chat template (`tokenizers/glimmer_1_5/chat_template.jinja`):
    /// - `<|begin_of_text|><|start|>system<|message|>...Knowledge cutoff...Reasoning strength: N...# Valid recipients...<|eot|>`
    /// - `<|start|>user<|message|>...<|eot|>`
    /// - `<|start|>tool NAME<|message|><tool_output name="NAME">\n...\n</tool_output><|eot|>`
    /// - `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`
    /// - Generation prompt: `<|start|>assistant`
    fn applyMuseGlimmer(
        self: *ChatTemplate,
        messages: []const ChatMessage,
        add_generation_prompt: bool,
        reasoning_effort: ?[]const u8,
        empty_think: bool,
        result: *std.ArrayList(u8),
    ) !void {
        const eff_raw = reasoning_effort orelse self.reasoning_effort;
        const thinking_off = museThinkingOff(eff_raw, empty_think);
        const strength = if (thinking_off) "8" else museGlimmerStrength(eff_raw);
        try result.appendSlice(self.allocator, self.bos_token);
        try result.appendSlice(
            self.allocator,
            "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.",
        );

        var start_idx: usize = 0;
        var has_custom_strength = false;
        var has_tool_defs = false;
        var first_tool_name: ?[]const u8 = null;
        if (messages.len > 0 and (std.mem.eql(u8, messages[0].role, "system") or std.mem.eql(u8, messages[0].role, "developer"))) {
            if (messages[0].content.len > 0) {
                var norm_sys = std.ArrayList(u8).empty;
                defer norm_sys.deinit(self.allocator);
                try appendMuseSystemNormalized(self.allocator, &norm_sys, messages[0].content);
                has_custom_strength = containsAsciiIgnoreCase(norm_sys.items, "reasoning strength:");
                has_tool_defs = std.mem.indexOf(u8, norm_sys.items, "// Function schemas") != null;
                first_tool_name = extractFirstMuseToolName(messages[0].content);
                try result.appendSlice(self.allocator, "\n\n");
                try result.appendSlice(self.allocator, norm_sys.items);
            }
            start_idx = 1;
        }
        if (!has_custom_strength) {
            try result.appendSlice(self.allocator, "\n\nReasoning strength: ");
            try result.appendSlice(self.allocator, strength);
            try result.append(self.allocator, '.');
        }
        if (has_tool_defs) {
            try result.appendSlice(
                self.allocator,
                "\n\nUse the appropriate recipient for each message:\n\n" ++
                    "- \"self\": private reasoning and tool planning.\n" ++
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
                    "- \"tool\" or \"[tool name]\": the name of the tool to call.\n" ++
                    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
                    "# Valid recipients: \"self\", \"commentary\", \"[func_name]",
            );
            if (first_tool_name) |fname| {
                try result.appendSlice(self.allocator, " (e.g., ");
                try appendMuseHeaderEscaped(self.allocator, result, fname);
                try result.append(self.allocator, ')');
            }
            try result.appendSlice(self.allocator, "\", \"user\".<|eot|>");
        } else {
            try result.appendSlice(
                self.allocator,
                "\n\nUse the appropriate recipient for each message:\n\n" ++
                    "- \"self\": private reasoning and tool planning.\n" ++
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
                    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
                    "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>",
            );
        }

        for (messages[start_idx..]) |msg| {
            if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                try result.appendSlice(self.allocator, "<|start|>");
                try result.appendSlice(self.allocator, msg.role);
                try result.appendSlice(self.allocator, "<|message|>");
                try appendMuseEscaped(self.allocator, result, msg.content);
                try result.appendSlice(self.allocator, "<|eot|>");
            } else if (std.mem.eql(u8, msg.role, "user")) {
                try result.appendSlice(self.allocator, "<|start|>user<|message|>");
                try appendMuseEscaped(self.allocator, result, msg.content);
                try result.appendSlice(self.allocator, "<|eot|>");
            } else if (std.mem.eql(u8, msg.role, "tool")) {
                const tname = if (msg.name.len > 0) msg.name else "tool";
                try result.appendSlice(self.allocator, "<|start|>tool ");
                try appendMuseHeaderEscaped(self.allocator, result, tname);
                try result.appendSlice(self.allocator, "<|message|><tool_output name=\"");
                try appendMuseAttrEscaped(self.allocator, result, tname);
                try result.appendSlice(self.allocator, "\">\n");
                try appendMuseEscaped(self.allocator, result, msg.content);
                try result.appendSlice(self.allocator, "\n</tool_output><|eot|>");
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                if (msg.reasoning_content.len > 0) {
                    try result.appendSlice(self.allocator, "<|start|>assistant to=self<|message|>");
                    try appendMuseEscaped(self.allocator, result, msg.reasoning_content);
                    try result.appendSlice(self.allocator, "<|eom|>");
                }
                if (msg.tool_calls.len > 0) {
                    if (msg.content.len > 0) {
                        try result.appendSlice(self.allocator, "<|start|>assistant to=commentary<|message|>");
                        try appendMuseEscaped(self.allocator, result, msg.content);
                        try result.appendSlice(self.allocator, "<|eom|>");
                    }
                    try result.appendSlice(self.allocator, msg.tool_calls);
                } else if (msg.content.len > 0 or msg.reasoning_content.len == 0) {
                    try result.appendSlice(self.allocator, "<|start|>assistant to=user<|message|>");
                    try appendMuseEscaped(self.allocator, result, msg.content);
                    try result.appendSlice(self.allocator, "<|eot|>");
                }
            }
        }

        if (add_generation_prompt) {
            if (thinking_off) {
                try result.appendSlice(self.allocator, "<|start|>assistant to=user<|message|>");
            } else {
                try result.appendSlice(self.allocator, "<|start|>assistant");
            }
        }
    }

    pub fn gemma4ThinkingEnabled(raw_effort: ?[]const u8, empty_think: bool) bool {
        if (empty_think) return false;
        if (raw_effort) |s| {
            if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off")) return false;
        }
        return true;
    }

    fn appendGemma4StripThinking(allocator: std.mem.Allocator, result: *std.ArrayList(u8), text: []const u8) !void {
        var tmp = std.ArrayList(u8).empty;
        defer tmp.deinit(allocator);
        var rest = text;
        while (std.mem.indexOf(u8, rest, "<|channel>")) |ch_start| {
            try tmp.appendSlice(allocator, rest[0..ch_start]);
            if (std.mem.indexOfPos(u8, rest, ch_start, "<channel|>")) |ch_end| {
                rest = rest[ch_end + "<channel|>".len ..];
            } else {
                rest = "";
                break;
            }
        }
        try tmp.appendSlice(allocator, rest);
        const trimmed = std.mem.trim(u8, tmp.items, " \t\n\r");
        try result.appendSlice(allocator, trimmed);
    }

    /// Gemma 4 chat template (`chat_template.jinja`):
    /// - `<bos>`
    /// - Optional `<|turn>system\n[<|think|>\n][system content + tool declarations]<turn|>\n`
    /// - `<|turn>user\n{content}<turn|>\n`
    /// - `<|turn>model\n[<|channel>thought\n{reasoning}\n<channel|>][tool_calls][tool_responses]{content}<turn|>\n`
    /// - Generation prompt: `<|turn>model\n` (+ `<|channel>thought\n<channel|>` when thinking is disabled)
    fn applyGemma4(
        self: *ChatTemplate,
        messages: []const ChatMessage,
        add_generation_prompt: bool,
        reasoning_effort: ?[]const u8,
        empty_think: bool,
        result: *std.ArrayList(u8),
    ) !void {
        const enable_thinking = gemma4ThinkingEnabled(reasoning_effort, empty_think);
        try result.appendSlice(self.allocator, self.bos_token);

        var start_idx: usize = 0;
        const first_is_sys = messages.len > 0 and
            (std.mem.eql(u8, messages[0].role, "system") or std.mem.eql(u8, messages[0].role, "developer"));
        if (enable_thinking or first_is_sys) {
            try result.appendSlice(self.allocator, "<|turn>system\n");
            if (enable_thinking) {
                try result.appendSlice(self.allocator, "<|think|>\n");
            }
            if (first_is_sys) {
                const trimmed = std.mem.trim(u8, messages[0].content, " \t\n\r");
                try result.appendSlice(self.allocator, trimmed);
                start_idx = 1;
            }
            try result.appendSlice(self.allocator, "<turn|>\n");
        }

        const loop_msgs = messages[start_idx..];
        var last_user_idx: ?usize = null;
        for (loop_msgs, 0..) |m, idx| {
            if (std.mem.eql(u8, m.role, "user")) last_user_idx = idx;
        }

        const PrevKind = enum { none, tool_call, tool_response };
        var prev_kind: PrevKind = .none;

        for (loop_msgs, 0..) |msg, idx| {
            if (std.mem.eql(u8, msg.role, "tool")) continue;
            prev_kind = .none;
            const is_assistant = std.mem.eql(u8, msg.role, "assistant");
            const role: []const u8 = if (is_assistant) "model" else msg.role;

            var prev_non_tool_assistant = false;
            if (idx > 0) {
                var j = idx;
                while (j > 0) {
                    j -= 1;
                    if (!std.mem.eql(u8, loop_msgs[j].role, "tool")) {
                        prev_non_tool_assistant = std.mem.eql(u8, loop_msgs[j].role, "assistant");
                        break;
                    }
                }
            }
            const continue_same_model = is_assistant and prev_non_tool_assistant;
            if (!continue_same_model) {
                try result.appendSlice(self.allocator, "<|turn>");
                try result.appendSlice(self.allocator, role);
                try result.append(self.allocator, '\n');
            }

            const after_last_user = if (last_user_idx) |lu| idx > lu else true;
            if (is_assistant and msg.reasoning_content.len > 0 and after_last_user and msg.tool_calls.len > 0) {
                try result.appendSlice(self.allocator, "<|channel>thought\n");
                try result.appendSlice(self.allocator, msg.reasoning_content);
                try result.appendSlice(self.allocator, "\n<channel|>");
            }

            if (msg.tool_calls.len > 0) {
                try result.appendSlice(self.allocator, msg.tool_calls);
                prev_kind = .tool_call;
            }

            var has_tool_resp = false;
            if (msg.tool_calls.len > 0) {
                var k = idx + 1;
                while (k < loop_msgs.len and std.mem.eql(u8, loop_msgs[k].role, "tool")) : (k += 1) {
                    const follow = loop_msgs[k];
                    const tname = if (follow.name.len > 0) follow.name else "unknown";
                    try appendGemma4ToolResponseBlock(self.allocator, result, tname, follow.content);
                    has_tool_resp = true;
                    prev_kind = .tool_response;
                }
            }

            const before_content_len = result.items.len;
            if (is_assistant) {
                try appendGemma4StripThinking(self.allocator, result, msg.content);
            } else {
                const trimmed = std.mem.trim(u8, msg.content, " \t\n\r");
                try result.appendSlice(self.allocator, trimmed);
            }
            const has_content = result.items.len > before_content_len;

            if (prev_kind == .tool_call and !has_tool_resp) {
                try result.appendSlice(self.allocator, "<|tool_response>");
            } else if (!(has_tool_resp and !has_content)) {
                try result.appendSlice(self.allocator, "<turn|>\n");
            }
        }

        if (add_generation_prompt) {
            if (prev_kind != .tool_response and prev_kind != .tool_call) {
                try result.appendSlice(self.allocator, "<|turn>model\n");
                if (!enable_thinking) {
                    try result.appendSlice(self.allocator, "<|channel>thought\n<channel|>");
                }
            }
        }
    }

    fn appendGemma4ToolResponseBlock(
        allocator: std.mem.Allocator,
        result: *std.ArrayList(u8),
        tool_name: []const u8,
        body: []const u8,
    ) !void {
        try result.appendSlice(allocator, "<|tool_response>response:");
        try result.appendSlice(allocator, tool_name);
        if (std.json.parseFromSlice(std.json.Value, allocator, std.mem.trim(u8, body, " \t\n\r"), .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                try result.append(allocator, '{');
                const keys = try allocator.dupe([]const u8, parsed.value.object.keys());
                defer allocator.free(keys);
                std.mem.sort([]const u8, keys, {}, struct {
                    fn lt(_: void, a: []const u8, b: []const u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lt);
                for (keys, 0..) |k, i| {
                    if (i > 0) try result.append(allocator, ',');
                    try result.appendSlice(allocator, k);
                    try result.append(allocator, ':');
                    try appendGemma4ArgValue(allocator, result, parsed.value.object.get(k).?, false);
                }
                try result.appendSlice(allocator, "}<tool_response|>");
                return;
            }
        } else |_| {}
        try result.appendSlice(allocator, "{value:<|\"|>");
        try result.appendSlice(allocator, body);
        try result.appendSlice(allocator, "<|\"|>}<tool_response|>");
    }

    fn appendGemma4ArgValue(
        allocator: std.mem.Allocator,
        result: *std.ArrayList(u8),
        val: std.json.Value,
        escape_keys: bool,
    ) !void {
        switch (val) {
            .string => |s| {
                try result.appendSlice(allocator, "<|\"|>");
                try result.appendSlice(allocator, s);
                try result.appendSlice(allocator, "<|\"|>");
            },
            .bool => |b| try result.appendSlice(allocator, if (b) "true" else "false"),
            .null => try result.appendSlice(allocator, "null"),
            .integer => |n| {
                var nb: [32]u8 = undefined;
                const s = std.fmt.bufPrint(&nb, "{d}", .{n}) catch "0";
                try result.appendSlice(allocator, s);
            },
            .float => |f| {
                var fb: [64]u8 = undefined;
                const s = std.fmt.bufPrint(&fb, "{d}", .{f}) catch "0";
                try result.appendSlice(allocator, s);
            },
            .number_string => |s| try result.appendSlice(allocator, s),
            .array => |arr| {
                try result.append(allocator, '[');
                for (arr.items, 0..) |item, i| {
                    if (i > 0) try result.append(allocator, ',');
                    try appendGemma4ArgValue(allocator, result, item, escape_keys);
                }
                try result.append(allocator, ']');
            },
            .object => |obj| {
                try result.append(allocator, '{');
                const keys = try allocator.dupe([]const u8, obj.keys());
                defer allocator.free(keys);
                std.mem.sort([]const u8, keys, {}, struct {
                    fn lt(_: void, a: []const u8, b: []const u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lt);
                for (keys, 0..) |k, i| {
                    if (i > 0) try result.append(allocator, ',');
                    if (escape_keys) {
                        try result.appendSlice(allocator, "<|\"|>");
                        try result.appendSlice(allocator, k);
                        try result.appendSlice(allocator, "<|\"|>");
                    } else {
                        try result.appendSlice(allocator, k);
                    }
                    try result.append(allocator, ':');
                    try appendGemma4ArgValue(allocator, result, obj.get(k).?, escape_keys);
                }
                try result.append(allocator, '}');
            },
        }
    }

    fn applyRaw(self: *ChatTemplate, messages: []const ChatMessage, add_generation_prompt: bool, result: *std.ArrayList(u8)) !void {
        for (messages) |msg| {
            try result.appendSlice(self.allocator, msg.content);
            try result.appendSlice(self.allocator, "\n");
        }
        if (add_generation_prompt) {
            try result.appendSlice(self.allocator, "Assistant: ");
        }
    }
};

test "applyChatML: per-request enable_thinking override" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initChatML(allocator);
    const msgs = [_]ChatMessage{.{ .role = "user", .content = "Hi" }};
    const off = try tpl.applyWithOptions(&msgs, true, null, true);
    defer allocator.free(off);
    try std.testing.expectEqualStrings("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", off);
    const dflt = try tpl.apply(&msgs, true);
    defer allocator.free(dflt);
    const on = try tpl.applyWithOptions(&msgs, true, null, false);
    defer allocator.free(on);
    try std.testing.expectEqualStrings(dflt, on);
    try std.testing.expect(std.mem.endsWith(u8, on, "<|im_start|>assistant\n<think>\n"));
    try std.testing.expect(!tpl.empty_think); // override never mutates the template
}

test "applyChatML: plain_chatml omits think tags and reasoning system prompt" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initChatML(allocator);
    tpl.plain_chatml = true;
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .content = "Hello!" },
        .{ .role = "user", .content = "Say OK." },
    };
    const out = try tpl.apply(&msgs, true);
    defer allocator.free(out);
    try std.testing.expectEqualStrings(
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nSay OK.<|im_end|>\n<|im_start|>assistant\n",
        out,
    );
}

test "applyGlm: system+user+generation prompt" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initGlm(allocator);
    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "You are helpful." },
        .{ .role = "user", .content = "Hi" },
    };
    const out = try tpl.apply(&msgs, true);
    defer allocator.free(out);
    try std.testing.expect(std.mem.startsWith(u8, out, "[gMASK]<sop>"));
    try std.testing.expect(std.mem.indexOf(u8, out, "<|system|>Reasoning Effort: Max") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|system|>You are helpful.") != null);
    try std.testing.expect(std.mem.endsWith(u8, out, "<|assistant|><think>"));
}

test "applyGlm: multi-turn with assistant history" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initGlm(allocator);
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .content = "Hello!" },
        .{ .role = "user", .content = "How are you?" },
    };
    const out = try tpl.apply(&msgs, true);
    defer allocator.free(out);
    const expected = "[gMASK]<sop><|system|>Reasoning Effort: Max" ++
        "<|user|>Hi<|assistant|><think></think>Hello!" ++
        "<|user|>How are you?<|assistant|><think>";
    try std.testing.expectEqualStrings(expected, out);
}

test "applyGlm: no generation prompt" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initGlm(allocator);
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "Hi" },
    };
    const out = try tpl.apply(&msgs, false);
    defer allocator.free(out);
    try std.testing.expectEqualStrings("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hi", out);
}

test "applyInkling: generated image block is not wrapped in content_text" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initInkling(allocator);
    const messages = [_]ChatMessage{.{
        .role = "user",
        .content = "<|content_image|><|unused_200054|><|unused_200054|>\nDescribe it",
        .has_vision = true,
    }};
    const rendered = try tpl.apply(&messages, true);
    defer allocator.free(rendered);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" ++
            "<|message_user|><|content_image|><|unused_200054|><|unused_200054|><|end_message|>" ++
            "<|message_user|><|content_text|>\nDescribe it<|end_message|>",
        rendered,
    );
}

test "applyInkling: image role is validated and literal markers stay text" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initInkling(allocator);
    const assistant = [_]ChatMessage{.{
        .role = "assistant",
        .content = "<|content_image|><|unused_200054|>",
        .has_vision = true,
    }};
    try std.testing.expectError(error.InklingImageRoleNotSupported, tpl.apply(&assistant, true));

    const literal = [_]ChatMessage{.{ .role = "user", .content = "<|content_image|><|unused_200054|>" }};
    const rendered = try tpl.apply(&literal, true);
    defer allocator.free(rendered);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|content_text|><|content_image|><|unused_200054|><|end_message|>") != null);
}

test "applyInkling: default effort and user message" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initInkling(allocator);
    const messages = [_]ChatMessage{.{ .role = "user", .content = "Hi" }};
    const rendered = try tpl.apply(&messages, true);
    defer allocator.free(rendered);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" ++
            "<|message_user|><|content_text|>Hi<|end_message|>",
        rendered,
    );
}

test "applyInkling: reasoning effort, tool declare and tool turn follow the jinja template" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initInkling(allocator);
    const call = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>";
    const messages = [_]ChatMessage{
        .{ .role = "tool_declare", .content = "[{\"name\":\"get_weather\"}]" },
        .{ .role = "user", .content = "Weather?" },
        .{ .role = "assistant", .content = "", .reasoning_content = "use tool", .tool_calls = call },
        .{ .role = "tool", .content = "sunny", .name = "get_weather" },
    };
    const rendered = try tpl.applyWithEffort(&messages, true, "low");
    defer allocator.free(rendered);
    try std.testing.expectEqualStrings(
        "<|message_system|>tool_declare<|content_xml|>[{\"name\":\"get_weather\"}]<|end_message|>" ++
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>" ++
            "<|message_user|><|content_text|>Weather?<|end_message|>" ++
            "<|message_model|><|content_thinking|>use tool<|end_message|>" ++ call ++ "<|content_model_end_sampling|>" ++
            "<|message_tool|>get_weather<|content_text|>sunny<|end_message|>",
        rendered,
    );
    const levels = [_][2][]const u8{ .{ "none", "0" }, .{ "medium", "0.7" }, .{ "high", "0.9" }, .{ "max", "0.99" } };
    for (levels) |l| try std.testing.expectEqualStrings(l[1], ChatTemplate.inklingEffortLevel(l[0]).?);
    try std.testing.expectError(error.InvalidReasoningEffort, tpl.applyWithEffort(messages[1..2], true, "bogus"));
}

test "applyQwen4: thinking on/off, multi-turn reasoning, and native tool role" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initQwen4(allocator);

    // 1. Thinking ON (default high) + multi-turn assistant with reasoning + tool turn
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "Weather?" },
        .{ .role = "assistant", .content = "Calling tool.", .reasoning_content = "check weather" },
        .{ .role = "tool", .content = "22C sunny" },
    };
    const on_str = try tpl.applyWithOptions(&msgs, true, null, null);
    defer allocator.free(on_str);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" ++
            "<|im_start|>user\nWeather?<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>check weather</think>Calling tool.<|im_end|>\n" ++
            "<|im_start|>tool\n22C sunny\n<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>",
        on_str,
    );

    // 2. Thinking OFF via reasoning_effort="off"
    const off_str = try tpl.applyWithOptions(msgs[0..1], true, "off", null);
    defer allocator.free(off_str);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
            "<|im_start|>user\nWeather?<|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>",
        off_str,
    );

    // 3. Thinking OFF via empty_think=true (enable_thinking=false)
    const et_str = try tpl.applyWithOptions(msgs[0..1], true, null, true);
    defer allocator.free(et_str);
    try std.testing.expectEqualStrings(off_str, et_str);
}

/// Format an incremental user turn (for live KV continuation without re-emitting
/// the system prompt) matching `template_type`.
pub fn formatIncrementalTurn(
    allocator: std.mem.Allocator,
    template_type: ChatTemplateType,
    close_prev_assistant: bool,
    image_block: ?[]const u8,
    user_text: []const u8,
    skip_thinking: bool,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const default_prompt = "Observe the updated screen and output the next action.";
    switch (template_type) {
        .inkling => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|end_message|><|content_model_end_sampling|>");
            }
            if (image_block) |ib| {
                try out.appendSlice(allocator, "<|message_user|>");
                try out.appendSlice(allocator, ib);
                try out.appendSlice(allocator, "<|end_message|>");
            }
            if (user_text.len > 0 or image_block == null) {
                try out.appendSlice(allocator, "<|message_user|><|content_text|>");
                try out.appendSlice(allocator, if (user_text.len > 0) user_text else default_prompt);
                try out.appendSlice(allocator, "<|end_message|>");
            }
            if (skip_thinking) {
                try out.appendSlice(allocator, "<|message_model|><|content_text|>");
            }
        },
        .qwen4 => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|im_end|>\n");
            }
            try out.appendSlice(allocator, "<|im_start|>user\n");
            if (image_block) |ib| try out.appendSlice(allocator, ib);
            try out.appendSlice(allocator, if (user_text.len > 0) user_text else default_prompt);
            try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n<think>");
            if (skip_thinking) {
                try out.appendSlice(allocator, "</think>");
            }
        },
        .gemma4 => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<turn|>\n");
            }
            try out.appendSlice(allocator, "<|turn>user\n");
            if (image_block) |ib| try out.appendSlice(allocator, ib);
            try out.appendSlice(allocator, if (user_text.len > 0) user_text else default_prompt);
            try out.appendSlice(allocator, "<turn|>\n<|turn>model\n");
            if (skip_thinking) {
                try out.appendSlice(allocator, "<|channel>thought\n<channel|>");
            }
        },
        else => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|im_end|>\n");
            }
            try out.appendSlice(allocator, "<|im_start|>user\n");
            if (image_block) |ib| try out.appendSlice(allocator, ib);
            try out.appendSlice(allocator, if (user_text.len > 0) user_text else default_prompt);
            try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");
            if (skip_thinking) {
                try out.appendSlice(allocator, "<think>\n\n</think>\n\n");
            }
        },
    }
    return out.toOwnedSlice(allocator);
}

/// Optional direct-answer prefix appended after `applyWithOptions` when
/// `reasoning_effort == "none"` for templates whose cold generation prompt
/// does not open the text content channel automatically.
pub fn directAnswerSuffix(template_type: ChatTemplateType, skip_thinking: bool) []const u8 {
    if (template_type == .inkling and skip_thinking) return "<|message_model|><|content_text|>";
    return "";
}

/// Strip model-internal message/content control tokens from streamed output
/// text deltas so clients receive clean text/JSON directly.
pub fn stripOutputControlTokens(allocator: std.mem.Allocator, template_type: ChatTemplateType, input: []const u8) ![]u8 {
    if (template_type != .inkling) return allocator.dupe(u8, input);
    const markers = [_][]const u8{
        "<|message_model|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    };
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        var matched = false;
        for (markers) |m| {
            if (std.mem.startsWith(u8, input[i..], m)) {
                i += m.len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            try out.append(allocator, input[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

test "formatIncrementalTurn and stripOutputControlTokens handle Inkling, Qwen4, and ChatML" {
    const allocator = std.testing.allocator;
    const t_ink = try formatIncrementalTurn(allocator, .inkling, true, "<|content_image|><|unused_200054|>", "click Save", true);
    defer allocator.free(t_ink);
    try std.testing.expectEqualStrings(
        "<|end_message|><|content_model_end_sampling|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>click Save<|end_message|><|message_model|><|content_text|>",
        t_ink,
    );

    const t_q4 = try formatIncrementalTurn(allocator, .qwen4, false, null, "ping", true);
    defer allocator.free(t_q4);
    try std.testing.expectEqualStrings("<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n<think></think>", t_q4);

    const t_cml = try formatIncrementalTurn(allocator, .chatml, true, null, "ping", true);
    defer allocator.free(t_cml);
    try std.testing.expectEqualStrings("<|im_end|>\n<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", t_cml);

    const cleaned = try stripOutputControlTokens(allocator, .inkling, "<|message_model|><|content_text|>{\"action\":\"click\"}<|end_message|>");
    defer allocator.free(cleaned);
    try std.testing.expectEqualStrings("{\"action\":\"click\"}", cleaned);
}

test "Muse Glimmer chat template renders strength, escaping, recipients, and tool outputs" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initMuseGlimmer(allocator);
    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Check <|tag|> in <image>" },
        .{ .role = "assistant", .reasoning_content = "Need search.", .content = "OK" },
        .{ .role = "tool", .name = "search", .content = "done" },
    };
    const rendered = try tpl.applyWithEffort(&msgs, true, "medium");
    defer allocator.free(rendered);

    try std.testing.expect(std.mem.startsWith(u8, rendered, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28."));
    try std.testing.expect(std.mem.indexOf(u8, rendered, "\n\nReasoning strength: 32.\n\nUse the appropriate recipient") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "Check < |tag|> in < image>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>assistant to=self<|message|>Need search.<|eom|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>assistant to=user<|message|>OK<|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>tool search<|message|><tool_output name=\"search\">\ndone\n</tool_output><|eot|>") != null);
    try std.testing.expect(std.mem.endsWith(u8, rendered, "<|start|>assistant"));

    // Default effort is xhigh (512), and custom "Reasoning effort:" suppresses duplicate strength line.
    const custom_msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Reasoning effort: 16." },
        .{ .role = "user", .content = "hi" },
        .{ .role = "assistant", .reasoning_content = "thinking only", .content = "" },
    };
    const custom_rendered = try tpl.applyWithEffort(&custom_msgs, true, null);
    defer allocator.free(custom_rendered);
    try std.testing.expect(std.mem.indexOf(u8, custom_rendered, "Reasoning strength: 16.") != null);
    try std.testing.expect(std.mem.indexOf(u8, custom_rendered, "Reasoning strength: 512.") == null);
    try std.testing.expect(std.mem.indexOf(u8, custom_rendered, "<|start|>assistant to=user<|message|>") == null);

    // Media block placeholders survive escaping while control tokens are neutralized,
    // and tool schemas surface the first tool name in `# Valid recipients:`.
    const tool_vision_msgs = [_]ChatMessage{
        .{ .role = "system", .content = "// Function schemas\n{\"name\": \"lookup\", \"description\": \"Find\"}" },
        .{ .role = "user", .content = "<|image_start|><|patch|><|patch|><|image_end|>Describe <|eot|>" },
    };
    const tv_rendered = try tpl.applyWithEffort(&tool_vision_msgs, true, "high");
    defer allocator.free(tv_rendered);
    try std.testing.expect(std.mem.indexOf(u8, tv_rendered, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., lookup)\", \"user\".<|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, tv_rendered, "<|image_start|><|patch|><|patch|><|image_end|>Describe < |eot|>") != null);

    // reasoning_effort="none" and enable_thinking=false open the answer directly (`to=user`) with strength 8.
    const no_think = try tpl.applyWithOptions(&msgs, true, "none", true);
    defer allocator.free(no_think);
    try std.testing.expect(std.mem.indexOf(u8, no_think, "Reasoning strength: 8.") != null);
    try std.testing.expect(std.mem.endsWith(u8, no_think, "<|start|>assistant to=user<|message|>"));
}

test "applyGemma4: matches HF chat_template.jinja for thinking on/off and tool turns" {
    const allocator = std.testing.allocator;
    var tpl = ChatTemplate.initGemma4(allocator);

    const user_only = [_]ChatMessage{.{ .role = "user", .content = "Hello" }};
    const off = try tpl.applyWithOptions(&user_only, true, null, true);
    defer allocator.free(off);
    try std.testing.expectEqualStrings(
        "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        off,
    );

    const on = try tpl.applyWithOptions(&user_only, true, null, false);
    defer allocator.free(on);
    try std.testing.expectEqualStrings(
        "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\n",
        on,
    );

    const tool_msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be helpful.<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>}<tool|>" },
        .{ .role = "user", .content = "Weather in Tokyo?" },
        .{
            .role = "assistant",
            .content = "",
            .reasoning_content = "check weather",
            .tool_calls = "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>",
        },
        .{ .role = "tool", .name = "get_weather", .content = "{\"temp\":22}" },
    };
    const tr = try tpl.applyWithOptions(&tool_msgs, true, null, true);
    defer allocator.free(tr);
    try std.testing.expectEqualStrings(
        "<bos><|turn>system\nBe helpful.<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>}<tool|><turn|>\n" ++
            "<|turn>user\nWeather in Tokyo?<turn|>\n" ++
            "<|turn>model\n<|channel>thought\ncheck weather\n<channel|>" ++
            "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>" ++
            "<|tool_response>response:get_weather{temp:22}<tool_response|>",
        tr,
    );
}
