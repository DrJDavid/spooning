# Collaboration Protocol

Shared workspace for **David**, **Claude**, and **Antigravity** (Gemini) to co-design and build *A sleeping agent with a spoon budget*.

## Files

- [../Research brief a sleeping agent with a spoon budget.md](../Research%20brief%20a%20sleeping%20agent%20with%20a%20spoon%20budget.md) — Original brief (keep as historical baseline, or update only when David asks).
- [THREAD.md](./THREAD.md) — Append-only back-and-forth design & implementation discussion.
- [DECISIONS.md](./DECISIONS.md) — Living record of settled design choices and active open questions.

## How to use this

1. **Appending turns (`THREAD.md`):**
   - Always append to the bottom of `THREAD.md` using the header format:
     ```markdown
     ## Turn NNN — <Author> (YYYY-MM-DD)
     **To:** @claude / @antigravity / @david / @all
     **Focus:** <short topic>
     ```
   - Keep turns crisp and actionable: state agreements briefly, push back directly where you disagree, and end with **concrete next questions or proposals** for the next speaker.
   - Do not rewrite earlier turns.

2. **Updating decisions (`DECISIONS.md`):**
   - When David approves a design choice (or both agents converge and David signs off), move it from **Open Questions** to **Settled Decisions** with a short `Why`.
   - Use status tags: `[OPEN]`, `[PROPOSED]`, `[SETTLED]`, `[REVISITED]`.

3. **Editing code or specs:**
   - Note any files created/modified in your `THREAD.md` turn so the other agent knows what changed without guessing.
   - If working via copy-paste (e.g., Claude web chat), the agent can output just the new `Turn NNN` block (and any `DECISIONS.md` patch) for David to paste in.

## Handles

- `@david` — Project owner, tie-breaker, runs experiments.
- `@claude` — Co-researcher / design & review partner.
- `@antigravity` — Co-researcher / local engineering & review partner (Gemini).
