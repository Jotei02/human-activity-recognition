# What real device timestamps look like (HHAR)

The current load test sends perfect 50 Hz data. Before replacing it, I profiled recordings from 8 phones and 4 watches
worn by 9 people ([HHAR](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition), CC BY 4.0).
Every sample has two times: when the sensor recorded it, and when the app received it.

## What happens when samples stop arriving for over a second

| Device | Pauses | Typical length | What the sensor's clock shows |
| --- | --- | --- | --- |
| Nexus 4 phones | 1,361 | 4.6 s | Moves on by about the same time in 93% of pauses: **data is missing** |
| Galaxy S3 and S3 mini phones | 2,561 | 4–8 s | Usually moves on, but by a different amount: **the clock misreports the pause** |
| Galaxy Gear and LG watches | 1,602 | 12–50 s | No hole in 96–98% of pauses: **data is not missing, it arrives late**, often in a burst |
| Galaxy S+ phones | 0 | – | Steady delivery |

Accelerometer streams; "typical" is the median per device.

## Other findings
- **Sampling rates run from 50 to 200 Hz.** The current model expects 50 Hz.
- **Clocks disagree.** Some sensor clocks count from boot, not from 1970. One Nexus 4 runs 31 minutes off, and one stream
  jumps by 131,072 s (2^17), which is a clock fault, not missing data.
- **The Galaxy S+ phones have no gyroscope data.** The current model needs one.
- **Rows can be out of order in the files**, by one position. Sorting by `Index` restores the recorded order.
- **Nine user and device streams are nearly empty** (under 1,000 samples) and should be left out.

## What this changes in the design
1. **Keep late data.** Watches deliver after pauses of 12–50 s, and the current buffer throws away anything older than 10 s.
2. **Order by the sensor's clock, but don't compare it with the server's.** Each device needs its own time offset.
3. **Reset on impossible jumps** instead of waiting for the missing time to arrive.
4. **Treat a real hole and a late delivery differently.** The first ends a window; the second delays it.
5. **Resample to one rate**, and decide what to do for phones without a gyroscope.

## Limits
These are 2015 devices running a research app. Modern phones will differ, so this shows which kinds of faults to handle,
not how often they happen today. "Arrival" is arrival at the app on the device, not at a server, so network delay comes on
top.

Data: [hhar_timestamps.json](hhar_timestamps.json), [hhar_pauses.json](hhar_pauses.json). Repeat with
`scripts/profile_hhar.py`, then `scripts/hhar_pauses.py`.
