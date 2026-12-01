# dmlx X Video Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a reviewed X draft containing a measured-data HTML animation and a genuine terminal artifact-audit recording, without running inference or posting publicly.

**Architecture:** A self-contained HTML page exposes deterministic animation frames through `window.renderFrame(milliseconds)`. Playwright captures PNG frames and ffmpeg encodes the motion graphic. A separate macOS Terminal session runs a read-only audit script against existing reports and raw Codex JSON; AVFoundation records that session. ffmpeg concatenates the two H.264 segments, and Playwright saves the result in X Drafts.

**Tech Stack:** HTML/CSS/JavaScript, Playwright 1.65.1 through MCP/npx, Node.js 25, ffmpeg 8.1.2, macOS Terminal/AVFoundation.

---

### Task 1: Freeze claims and storyboard

**Files:**
- Create: `artifacts/x_dmlx_video_draft_20261123/storyboard.json`
- Create: `artifacts/x_dmlx_video_draft_20261123/copy.md`
- Read: `artifacts/tree_verify_m_cost_20261121/REPORT.md`
- Read: `artifacts/codex_suite_20261122/REPORT.md`
- Read: `artifacts/clean_h2h_20261120/REPORT.md`
- Read: `artifacts/metal_tree_sample_20261120/REPORT.md`

- [ ] Record only these exact values: 42.890 short client tok/s; 34.730 mid-2K client tok/s; 46–64 to 24–36 ms/round draft; 84.2 to 54.9 seconds Codex mean wall; 1.53×; 8/8 matched passes; 0.2–0.3 seconds 8K disk-restore TTFT; 53–70 seconds comparison full re-prefill.
- [ ] Use five scenes: title (0–4s), sampled decode (4–11s), Codex outcome (11–20s), restart TTFT (20–27s), limits (27–33s). Append 10–12s of terminal audit footage.
- [ ] Label the terminal segment `ARTIFACT AUDIT · RECORDED AFTER THE RUNS`; never imply live inference.
- [ ] State the limits: Apple M4 Pro 48GB, fixed 256-token decode requests, four matched Codex tasks/eight paired runs, tree remains opt-in experimental, no comprehensive engine-superiority claim.
- [ ] Record every number's source in `copy.md` and run the x-post AI-flavor checklist. With no fresh-eyes subagent authorized, explicitly record self-review rather than claiming independent review.

### Task 2: Build deterministic HTML animation

**Files:**
- Create: `artifacts/x_dmlx_video_draft_20261123/animation.html`
- Create: `artifacts/x_dmlx_video_draft_20261123/render_frames.mjs`
- Create: `artifacts/x_dmlx_video_draft_20261123/validate_storyboard.py`
- Test: `artifacts/x_dmlx_video_draft_20261123/validate_storyboard.py`

- [ ] Write the validation first. It must reject unknown source values, missing provenance, a duration outside 33 seconds for the animation, and any scene overlap/gap.

```python
assert data["duration_ms"] == 33000
assert data["claims"]["short_tok_s"] == "42.890"
assert data["claims"]["mid_tok_s"] == "34.730"
assert data["claims"]["codex_mean"] == ["84.2", "54.9"]
assert all(item["source"] for item in data["provenance"])
```

- [ ] Run `python3 validate_storyboard.py`; confirm it fails before `storyboard.json` exists.
- [ ] Build a 1200×628 self-contained HTML page using the existing mono-research visual language. No external assets or network requests.
- [ ] Implement `window.renderFrame(ms)` to pause all CSS animations and set every counter, bar, scene opacity and transform from absolute time. The same input time must produce the same pixels.
- [ ] Capture frames at 30fps with Playwright, writing `frames/00000.png` through `frames/00989.png`. Use `page.evaluate(renderFrame, t)` before every screenshot and keep animations disabled between captures.
- [ ] Render frames 0, 330, 570, 780 and 989 first. Read those PNGs and fix clipping, contrast, overlap or selection highlights before rendering all frames.

### Task 3: Encode and verify the motion graphic

**Files:**
- Create: `artifacts/x_dmlx_video_draft_20261123/animation.mp4`
- Create: `artifacts/x_dmlx_video_draft_20261123/animation_contact_sheet.png`

- [ ] Encode with no audio and web-compatible H.264 pixels:

```bash
ffmpeg -y -framerate 30 -i frames/%05d.png \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p \
  -movflags +faststart animation.mp4
```

- [ ] Verify 33.0 seconds, 1200×628, 30fps and yuv420p with `ffprobe`.
- [ ] Extract a contact sheet from representative timestamps and read it back. Check that all displayed values match `storyboard.json` exactly.
- [ ] Re-render frame 0 and compare its hash with the earlier capture to verify deterministic rendering.

### Task 4: Record a real terminal audit and assemble the draft video

**Files:**
- Create: `artifacts/x_dmlx_video_draft_20261123/terminal_audit.sh`
- Create: `artifacts/x_dmlx_video_draft_20261123/terminal_raw.mp4`
- Create: `artifacts/x_dmlx_video_draft_20261123/terminal.mp4`
- Create: `artifacts/x_dmlx_video_draft_20261123/dmlx_progress.mp4`
- Create: `artifacts/x_dmlx_video_draft_20261123/final_contact_sheet.png`

- [ ] The audit script must use read-only commands: print the report headings, use Python standard library to recompute the four-task means from `summary_base.json` and `summary_super.json`, and show matched pass counts. It must not launch dmlx, Codex, pi, Docker or a model server.
- [ ] Open a clean Terminal window with large monospace text and run only this audit script. Record the Terminal screen using AVFoundation device `Capture screen 0`, with microphone disabled. Keep all unrelated windows and notifications out of the recording.
- [x] Stop recording automatically after the script finishes plus two seconds. Crop the dedicated Terminal window, verify the result, then delete the desktop-containing raw recording and rejected crops to avoid retaining unrelated on-screen information.
- [ ] Read a terminal frame back. Confirm the `ARTIFACT AUDIT` label and all recomputed values are legible and no private information is visible.
- [ ] Concatenate matching video streams and add faststart metadata:

```bash
ffmpeg -y -f concat -safe 0 -i segments.txt \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p \
  -movflags +faststart dmlx_progress.mp4
```

- [ ] Verify final duration is 43–45 seconds, then extract and inspect a final contact sheet covering every scene and the terminal segment.

### Task 5: Save an X draft and leave the benchmark untouched

**Files:**
- Create: `artifacts/x_dmlx_video_draft_20261123/drafts.png`
- Modify: `artifacts/x_dmlx_video_draft_20261123/copy.md`

- [ ] Confirm the background base/super batch is the only active inference workload; do not stop, restart or duplicate it.
- [ ] Open the X composer in the authenticated browser, fill the approved text and attach `dmlx_progress.mp4` through the hidden file input.
- [ ] Wait for media processing to finish. Close the composer and choose Save; do not click Post.
- [ ] Open Drafts and verify the new text and video thumbnail. Save `drafts.png` evidence and update `copy.md` with the local artifact path and draft status.
- [ ] Report the video path, draft status, verified media properties and any unverified limitation. Do not commit or push because the user did not request a commit for this artifact.
