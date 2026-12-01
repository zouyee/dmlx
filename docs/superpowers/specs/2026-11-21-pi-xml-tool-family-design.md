# Pi XML Tool Family Fix — Design

## Problem

Pi can address dmlx through an OpenAI-compatible model alias such as `m`. The chat history renderer already used the served model architecture (`state.model_name`) to select Qwen native tool formatting, but `buildToolSystem` selected the tool prompt from the request alias. For alias `m`, dmlx injected the generic JSON tool prompt into a Qwen/pi-adapted model, causing malformed or unparsed XML tool output.

## Design

Use the served model family first when building the tool system prompt:

1. Detect the family from `state.model_name`.
2. If the served family is known, use it.
3. Fall back to the request model name only when the served family is unknown.
4. Pass `state.model_name` from chat completions, streaming chat completions, and Responses paths into `buildToolSystem`.

## Verification

- Unit test: a request model alias `m` with served model `Qwen3_5ForConditionalGeneration` must produce the Qwen native `# Tools` prompt containing `<tool_call>` markup.
- Full `zig build test` must pass.
- Pi smoke fixture must pass with base Qwen3.8-27B and super-adapter after the fix.
