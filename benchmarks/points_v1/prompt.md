# The improved scorer

One Gemini 4 Hydrogen call per match, then the RollMetrics IBJJF rules engine. The Neon run uses Gemini 4 Neon with the same
prompt and settings.

| Setting | RollMetrics scorer, as run here | Improved scorer |
|---|---|---|
| Stills | one every 3 s | one every 2 s (at least 24) |
| Sheets | 12 stills | 8 stills, 2 columns, each 640 px wide |
| Thinking | low | medium |
| Rules in the prompt | original | adds the "IBJJF scoring rules" line below |

Stills have the scoreboard masked and a `t=+...s` stamp. The first image is one still near the start, to say who is who.

## Prompt

```text
You are an official IBJJF Black Belt Referee scoring a BJJ match from scoreboard-masked video frames.
Division: {age} {belt} BELT (GI). Active Bout Window: 0.0s to {duration}s.
ATHLETE IDENTITY ANCHOR (the first image is a still near the start of the bout):
- Athlete A = {appearance of A} (starts on the LEFT of the mat).
- Athlete B = {appearance of B} (starts on the RIGHT of the mat).
Chronologically detect every real IBJJF point-scoring position (takedown=2, sweep=2, knee_on_belly=2, guard_pass=3, mount=4, back_control=4; set hold_duration_sec >= 3.0 ONLY if stabilized 3 full seconds in-bounds, or 1.0..2.5s if incomplete for +1 advantage), explicit near-score advantages, minor_foul penalties (guard_pull_without_grip, stalling, fleeing_mat_bounds), serious_foul DQs, and tap submissions.
IBJJF scoring rules: a guard pull (athlete sits/pulls opponent into guard) is NOT a takedown; a guard_pass requires clearing the legs completely past half-guard; a sweep must start from guard/half-guard; brief scrambles or out-of-bounds transitions without 3s of stabilized control do NOT score points.
Be conservative and accurate: emit ONLY genuine scoring exchanges, fouls, or submissions with exact `timestamp_sec` matching the `t=+...s` frame stamps.
Return JSON matching schema `{summary: string, events: [...]}`.
```
