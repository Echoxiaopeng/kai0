# Jobs to Be Done — Advantage Viewer

## Core jobs (no product names in the statement)

### J1 · QC a trajectory batch
> When I have a labeled robot dataset and need a clean training subset, I want to decide pass/fail per episode while watching the advantage curve, so I can export only trustworthy trajectories.

| Dimension | Evidence |
|-----------|----------|
| Functional | Mark pass/fail; export clean set; optionally relabel fails |
| Emotional | Confidence I’m not poisoning the next train run |
| Social | Hand off a defensible “reviewed” directory to teammates |

**Little Hire (repeated):** open ep → scrub curve → mark → next unmarked  
**Big Hire:** load dataset + label dir once

### J2 · Fix stage boundaries
> When stage GT splits look wrong on the video/curve, I want to place boundaries and write them back, so stage-conditioned training uses the right segments.

| Dimension | Evidence |
|-----------|----------|
| Functional | Set splits at frame; write parquet; delete bad ep |
| Emotional | Feel in control of GT without leaving the viewer |
| Social | Leaves an auditable stage_gt for the team |

**Little Hire:** scrub → Space split → W write → next ep

## Forces (review mode)

| Force | Reality in this tool |
|-------|----------------------|
| Push | Bad labels waste GPU; silent fails in train |
| Pull | Same screen as the curve; keyboard speed |
| Habit | Spreadsheet / ad-hoc scripts |
| Anxiety | Accidental fail cull; irreversible delete |

**UI response:** one primary job strip per mode; secondary tools collapsed; after mark → next unmarked; delete kept in danger zone.

## Competition (non-obvious)

- Doing nothing / shipping unreviewed data
- Notebook plots + CSV marks
- Manual folder copy without marks
