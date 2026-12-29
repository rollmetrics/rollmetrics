# Positions v1: can AI recognise no-gi positions, transitions and submissions?

We used live commentary and official results as the answer key, then showed two Gemini models the same moments as short
silent clips.

## Result

891 silent clips from 23 videos held out from all prompt work. Each model was run once with the same prompt.

| | Clips | Hydrogen, right group | Neon, right group | Neon, exact name | Always guessing the commonest group |
|---|---:|---:|---:|---:|---:|
| Positions | 465 | 62.2% (59 to 66) | **71.6%** (68 to 76) | 48.2% | 22.6% |
| Transitions | 326 | 67.8% (63 to 73) | 69.3% (64 to 75) | 53.7% | 34.4% |
| Submissions | 100 | 83.0% (76 to 92) | 85.0% (78 to 91) | 50.0% | 38.0% |

Brackets are 95% ranges from resampling whole videos. The difference between the models is clear for positions only
(+5 to +14 points). It cost $9.48 for Hydrogen and $20.84 for Neon at our price assumption ($1.50/$7.50 and $3/$15 per
million tokens in/out).

- **Strong:** on the feet (47 of 49), arm chokes (34 of 36), guard (71 of 78), mount (20 of 23, Hydrogen 4 of 23).
- **Weak:** leg entanglements (41 of 84) and half guard (23 of 47). Neither model named saddle on any of the 14 saddle clips.
- **Stated confidence is useful.** At 0.95 or more, Neon had the right group on 238 of 279 clips, against 406 of 612 for the rest.
- **Prompt changes did not help.** Six prompt or clip changes were tried on 150 practice clips from other videos. The best
  one gained 10 points on the 63 clips that inspired it and lost 2 on 87 fresh ones. See `practice_answers.csv`.

![Map of positions, transitions and submissions with Neon's score on each](map.png)

The map covers all 522 matches. The ring and % show how often Neon named the right group. Spots with fewer than 10 test
clips have no score. Figures are drawn from [GrappleMap](https://github.com/Eelis/GrappleMap).

## Files

| File | What it holds |
|---|---|
| `events.csv` | The 39 YouTube videos (about 150 hours) and their split |
| `names.json` | The locked list: 70 names in 22 groups, with definitions |
| `labels.csv` | 2,960 labelled moments: video id, time, name, group, `certain` or `likely` |
| `answers.csv` | The 892 test clips and both models' answers (one frozen title card was not run) |
| `practice_answers.csv` | The 150 practice clips and the answers for each change tried |
| `prompt.md` | The exact test prompt and settings |
| `score.py` | Recomputes the scores: `python3 score.py`, no packages needed |

This folder stores video ids, times and labels only. It holds no footage, transcripts or quotes.

## How the labels were made

1. 522 no-gi matches from ADCC, UFC BJJ, Polaris and the Craig Jones Invitational.
2. Gemini 4 Neon read each match's commentary and picked moments from the locked list. It had to give a quote for each one,
   and code checked that the quote is really in the captions.
3. A moment is `certain` when a separate remark backs it up. A move must also end where it is meant to, so a stopped knee
   cut is not a knee cut. Otherwise it is `likely`.
4. Submissions count only when they ended the match. 220 matches ended that way and 203 have a known submission. 192 of
   those are on the list, 140 named by official results and 52 by commentary.
5. The test uses `certain` moments only. Each clip runs from 15 seconds before the call (20 for submissions) to 2 seconds after.

## Splits

| Split | Videos | Use |
|---|---:|---|
| learn, check | 16 | build the list, practise prompts (6 of the 16 were used for practice clips) |
| locked | 23 | the test |

## Limits

- **Labels are not hand made.** On the clips a grappler had checked earlier, `certain` was right on 17 of 18 and `likely`
  on 19 of 23. That is a small sample, and an earlier method had found all of those clips.
- **Gemini on both sides.** A Gemini model read the commentary and Gemini models were tested. The reader saw only text and
  the tested models saw only silent video, but they could share habits.
- **Neon was chosen after Hydrogen's test result was known**, and it was the best of seven things tried in practice.
- **Commentators skip things**, so the counts show what they call, and rare or obvious positions are under-counted.
- **The AI is given the right moment.** This tests recognition. Following a whole match is a separate test.
- The same athlete can appear in more than one split.
