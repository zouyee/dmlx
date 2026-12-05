# Software Design Philosophy

Based on John Ousterhout's *A Philosophy of Software Design*.

## Core Thesis

**The core challenge of software design is managing complexity.**

## Key Principles

### 1. Deep Modules > Shallow Modules

- **Deep module**: simple interface, rich implementation (good)
- **Shallow module**: complex interface, does very little (bad)

Unix file I/O is deep: 5 syscalls expose a powerful filesystem.
Java I/O is shallow: requires composing multiple stream classes.

### 2. Define Errors Out of Existence

- Reduce exception handling by redesigning semantics
- `unset(key)` succeeds even if key doesn't exist
- `substring(start, end)` auto-clips out-of-bounds
- Prefer masking/aggregation over propagating exceptions

### 3. Pull Complexity Downward

- When complexity is unavoidable, absorb it in the module
- Don't push hard decisions to callers
- Developers > Users (suffer so users don't)

### 4. Information Hiding

- Each module encapsulates design decisions
- Don't leak the same decision across multiple modules
- Split by information hiding, not by execution order

### 5. Comments Capture WHY, Not WHAT

- Comments describe constraints, side effects, design decisions
- Don't repeat what the code already shows
- Write interface comments BEFORE implementation

## Red Flags

| Signal | Meaning |
|--------|---------|
| Shallow Module | Interface as complex as implementation |
| Information Leakage | Same decision in multiple modules |
| Pass-Through Method | Method just forwards to another |
| Vague Name | Name too generic (`data`, `result`, `tmp`) |
| Comment Repeats Code | Waste of space |

## Design It Twice

For any important decision, conceive at least two approaches before choosing.

## Checklist

- [ ] Is this module deep (simple interface, rich impl)?
- [ ] Can errors be defined out of existence?
- [ ] Is complexity pushed to callers?
- [ ] Does this comment explain WHY, not WHAT?
- [ ] Are names precise and consistent?
