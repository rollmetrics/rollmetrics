# Points v1: does the scorer need the referee?

58 matches from one tournament stream, with every point timed from the scoreboard. We score the same matches with the
referee visible and with him tracked and blacked out.

This follows the referee-masked study in [`scoreboard_v2`](../scoreboard_v2/RESULTS.md). That one measures winners and
final scores on 25 broadcast matches. This one checks each point: right athlete, within 15 seconds.

## Result

Points F1. Brackets are 95% ranges from resampling whole matches.

| | Referee hidden | Referee visible | Visible minus hidden |
|---|---:|---:|---:|
| **All 58 matches** | | | |
| RollMetrics scorer (Hydrogen, a still every 3 s) | 0.35 | 0.41 | +0.05 (-0.06 to +0.17) |
| Improved scorer | 0.45 | **0.57** | +0.12 (+0.03 to +0.21) |
| Referee signal reader (9 Dec version) | | 0.47 | |
| **29 locked matches** | | | |
| RollMetrics scorer | 0.28 | 0.48 | +0.19 (+0.05 to +0.34) |
| Improved scorer | 0.42 | 0.52 | +0.10 (-0.05 to +0.25) |
| Improved scorer, Gemini 4 Neon | 0.48 | **0.71** | +0.23 (+0.10 to +0.35) |
| Referee signal reader | | 0.53 | |

Moving a scorer's own calls to random times gives 0.14 to 0.17, and 0.17 to 0.18 for Neon.

- **The improved scorer uses the referee.** On all 58 matches the gap is clear. On the 29 locked matches alone it is not.
- **It still works without him**, at about three times random timing.
- **Mount and back points are the weak spot.** With the referee hidden it finds 10 of 60 points that came in fours, 19 of 57
  that came in threes and 80 of 122 that came in twos.
- **A stronger model gains most with the referee in view.** We swapped Hydrogen for Neon and changed nothing else, on the 29
  locked matches. Neon beats Hydrogen by 0.19 (0.04 to 0.32) with him visible. With him hidden the gain is 0.06
  (-0.04 to 0.16), which could be zero.
- **Neon has the same weak spot.** It finds 23 of 32 points that came in fours with the referee visible, and 7 of 32 without him.
- Whether the referee is worth more to Neon than to Hydrogen is not settled (-0.05 to 0.31).
- The improved scorer costs about $0.06 a match with Hydrogen and $0.14 with Neon, at our price assumptions ($1.50/$7.50 and
  $3/$15 per million tokens in/out).

## Files

| File | What it holds |
|---|---|
| `matches.csv` | The 58 matches: start and end in the stream, split, age, belt |
| `truth.csv` | Every point, advantage and penalty: match, seconds from the start, athlete, value |
| `calls.csv` | Every point each system called. The `improved_neon` rows cover the locked matches only |
| `referee_boxes.csv` | The blackout box once a second, as shares of the picture width and height |
| `prompt.md` | The improved scorer's prompt and settings |
| `score.py` | Recomputes the table: `python3 score.py`, no packages needed |

The stream is Mat 1 of the 2026 Kuala Lumpur International Open: [YouTube](https://www.youtube.com/watch?v=HJcNjU2x94A).
Athletes are `top` or `bottom`, for their row on the scoreboard. This folder holds no footage and no names.

## How it was made

1. **Truth.** The scoreboard was read once a second with Gemini Flash-Lite. A change counts if it holds for 2 seconds.
   Teen, junior and juvenile matches were left out.
2. **Blackout.** YOLO11s-seg and BoT-SORT track every person at 8 fps. Flash-Lite picks the referee from numbered boxes every
   1 to 2 seconds. A solid box of fixed shape covers him, so it does not follow his arms. The athletes are drawn back on top.
3. **Improving.** All ideas were tried on the 29 `tune` matches with the referee hidden. The `locked` matches were used for
   the starting scorer, one middle version and the final one, then for Neon. Neon was added after the Hydrogen results
   were known, with its comparisons fixed before the run.
4. **Who is who.** Systems say athlete A or B. Each match uses the pairing with the scoreboard rows that finds more points.
   This favours every system in the same way, and `calls.csv` already has it applied.

## Limits

- One venue, one camera, gi only. Each setting was run once.
- No person has checked the scoreboard reading or the blackout. An AI check of 60 frames found the right person picked in 48 of
  57 usable frames, and at most 10% of him visible in 49 of 53. He still shows in some frames.
- `referee_boxes.csv` has the boxes only. The athlete outlines drawn back on top are not included.
- The original scorer's gap differs a lot between the two halves, so single-half results are noisy.
- Scoreboard times lag the move by a few seconds.
