# Data Audit — Human Rhythms (day-level state prediction)

- Built at: 2026-12-25T09:07:44
- Source: Human Rhythms Dataset, HAI Lab, University of Virginia (Zhao et al., IMWUT 2025).
- Labels: daily survey Q2 sleep quality, Q3 cognitive energy, Q4 physical energy (1–5).
- Prediction time: 09:00 local time on target day D; no D-day survey labels or full-day future data are used.

## Raw data audit

- Survey rows: 25704 raw → 25046 unique person-days, 165 participants.
- Duplicate groups: 592 (658 extra rows); conflicting-label groups excluded from main training: 522.
- Survey date range: 2021-09-07 → 2023-01-12.
- Sleep: 30756 main-sleep nights, 161 participants; 16251 nights ended by 09:00 (52.8%).
- Steps: 36884 participant-days aggregated from minute-level Fitbit Steps (166 participants).
- Resting heart rate: 32776 participant-days, 161 participants.
- Weather: daily 503 days (2021-09-01 → 2023-01-16); hourly 12072 hours; units converted to °C, mm, km/h.
- Campus events: 81 rows / 80 days; exams, breaks and other events are known in advance.
- COVID lag series: 135 days (2021-09-01 → 2022-01-13); later dates are NaN (no back-filling).

## Label distribution (deduplicated, non-conflicting rows)

| Target | N | Mean | SD | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| sleep_quality | 24524 | 3.919 | 0.985 | 522 | 1704 | 4732 | 9836 | 7730 |
| physical_energy | 24524 | 2.967 | 1.004 | 1762 | 6098 | 9256 | 6011 | 1397 |
| cognitive_energy | 24524 | 3.061 | 1.000 | 1583 | 5412 | 8832 | 7312 | 1385 |

## Split

- Seed: 42; eligible participants (≥30 days): 155; new-user holdout: 31; known users: 124; demo-only: 10.
- Date boundaries (known users): train ≤ 2022-08-17; validation ≤ 2022-10-30; known-user test after that.
- Participants are split before dates; no random person-day shuffling. New-user rows are never used for fitting or tuning.

| Split | Rows | Participants | Date range |
|---|---|---|---|
| train | 18428 | 124 | 2021-09-07 → 2022-08-17 |
| validation | 726 | 22 | 2022-08-18 → 2022-10-30 |
| known_user_test | 452 | 14 | 2022-10-31 → 2023-01-12 |
| new_user_test | 755 | 31 | 2021-12-24 → 2023-01-11 |
| new_user_other | 4467 | 31 | 2021-09-08 → 2022-10-30 |
| demo_only | 218 | 10 | 2021-09-09 → 2022-04-08 |

## Feature groups

| Group | Count |
|---|---|
| time | 9 |
| survey_history | 37 |
| sleep | 14 |
| heart_rate | 4 |
| steps | 6 |
| weather | 17 |
| events | 4 |
| covid | 2 |

## Leakage controls

- D survey labels are never features; survey features use only dates < D.
- Only main sleep ending on D at or before 09:00 is used as the current-night feature.
- Steps on D are counted only before 09:00; D-1 totals are used for previous day.
- D full-day weather is not used; D-1 daily + D 09:00 hourly only.
- Campus events on D are allowed because they are known in advance.
- COVID indicators use D-1 and a 7-day average up to D-1.

## Known limitations

- Fitbit Steps coverage depends on the downloaded per-participant files; missing days stay NaN (never filled with 0).
- AWARE screen/call/activity-recognition features are not included in this build (raw files are large); this is documented as a gap, not hidden.
- COVID series ends 2022-01-13; no future back-fill is performed.
- Labels are self-reported 1–5 survey answers, not clinical measurements.
