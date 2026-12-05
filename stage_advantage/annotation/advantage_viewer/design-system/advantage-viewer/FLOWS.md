# UX Flows — Advantage Viewer

Traces: provisional jobs J1 (QC batch), J2 (fix stage GT) from `JTBD.md`.

Reference sweep: none (no Refero/Mobbin in session).

## Screens

| ID | Name | Why human |
|----|------|-----------|
| SCR-01 | Review workspace | Watch curve + decide pass/fail |
| SCR-02 | Annotate workspace | Place splits + write |
| SCR-03 | Export tool (collapsed) | Batch outcome after many Little Hires |
| SCR-04 | Relabel tool (collapsed) | Recovery for fail/suspicious |

## Flow F1 — Review one episode (J1 Little Hire)

Happy path ≤4 steps. First value = mark decision.

```mermaid
flowchart LR
  A[SCR-01 Open / next unmarked ep] --> B[Watch video + curve]
  B --> C{Decide}
  C -->|pass / fail| D[Save mark]
  C -->|unclear| B
  D --> E[Advance to next unmarked]
  E --> A
  C -->|clear| F[Remove mark · stay]
```

**Onboarding:** none (Operate tool).  
**First value:** mark buttons on SCR-01.  
**Recovery:** clear mark; export/relabel only after many marks.

## Flow F2 — Annotate stage (J2 Little Hire)

```mermaid
flowchart LR
  A[SCR-02 Open ep] --> B[Scrub to boundary]
  B --> C[Set split Space]
  C --> D{More splits?}
  D -->|yes| B
  D -->|no| E[Write parquet W]
  E --> F[Next ep]
  F --> A
```

**Danger edge:** Delete ep → confirm → renumber (kept out of primary CTA row).

## Open decisions

- Auto-advance after mark: **on** (reduces Habit friction for J1).
- Pass/fail keys: `1` / `2` (Little Hire speed).
