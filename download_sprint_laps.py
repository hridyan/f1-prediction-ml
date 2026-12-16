"""Download each sprint's fastest lap per driver into data/raw/, one CSV per sprint (YYYY_RR_SFL.csv).

download.py saved sprint *results* with laps=False, which have no lap times. The practice-pace feature
uses the sprint fastest lap as the FP3 slot on sprint weekends, so this loads the laps.

Run from the repo root:   python download_sprint_laps.py
Safe to stop and rerun: sprints already saved are skipped. Waits by itself at the hourly request limit.
"""
import time
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.exceptions import FastF1CriticalError, RateLimitExceededError

ROOT = Path(__file__).parent
RAW = ROOT / 'data' / 'raw'
WAIT_MINUTES = 10

fastf1.set_log_level('ERROR')
fastf1.Cache.configure(cache_dir=str(ROOT / 'cache'))

# Every sprint that download.py already found: the *_S.csv files
sprints = sorted(RAW.glob('*_S.csv'))
saved = skipped = failed = 0

for n, path in enumerate(sprints, start=1):
    year, rnd = int(path.name[:4]), int(path.name[5:7])
    out = RAW / f'{year}_{rnd:02d}_SFL.csv'
    if out.exists():
        skipped += 1
        continue
    label = f'[{n}/{len(sprints)}] {year} R{rnd:02d} sprint'

    while True:
        try:
            session = fastf1.get_session(year, rnd, 'Sprint')
            # messages=True so FastF1 can mark laps deleted for track limits
            session.load(laps=True, telemetry=False, weather=False, messages=True)

            laps = session.laps
            valid = laps[laps['Deleted'] != True]                     # NaN (unknown) counts as valid
            fastest = valid.groupby('Driver')['LapTime'].min().dt.total_seconds()

            # Start from the results so drivers with no lap time (lap-1 DNF) are still listed, with a blank
            df = session.results[['Abbreviation', 'TeamName']].copy()
            df['FastestLap'] = df['Abbreviation'].map(fastest)
            df['Year'] = year
            df['Round'] = rnd
            df['Session'] = 'S'
            df.to_csv(out, index=False)
            print(f'saved   {label}  ({df["FastestLap"].notna().sum()} drivers with a lap)')
            saved += 1
            break

        except RateLimitExceededError:
            print(f'{time.strftime("%H:%M")} hourly request limit reached, waiting {WAIT_MINUTES} min...')
            time.sleep(WAIT_MINUTES * 60)
        except FastF1CriticalError as e:
            print(f'STOPPED {label}: {e}')
            raise SystemExit(1)
        except Exception as e:
            print(f'FAILED  {label}: {type(e).__name__}: {e}')
            failed += 1
            break

print(f'\nDone. saved {saved}, already had {skipped}, failed {failed}')
