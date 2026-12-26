# Where should activity recognition run?

Four designs, the same phone model, measured on the same laptop. This page says which to choose; the
[decision log](decisions.md) says how each came about.

| | A. Single server | B. Pipeline | C. Phone | D. Phone + second opinion |
| --- | --- | --- | --- | --- |
| Who computes | One server process | Gateway, log, workers, database | The phone | The phone, plus five models when it is unsure |
| Macro-F1, UCI HAR | 0.82 | 0.82 | 0.82 | **0.85** |
| Sent per hour of use | 11 MB | 11 MB | 10 KB, or nothing | As C if the five run on the phone; 1.5 MB more if on a server |
| Server processor per 1,000 phones | 1.6–1.7 cores | 2.6–2.7 cores | Almost none | As C, or 0.5 core more |
| When the server crashes | 840–1,440 of 2,280 predictions lost | Nothing lost, late by up to 7 s | Answers continue | Answers continue, for 3 s without help |
| Without a connection | No answers; catches up later | No answers; catches up later | Answers continue | Answers continue |

Sources: [A and B](results/pipeline.md), [C](results/phone_page.json), [D](results/second_opinion.md). A, B and C run the same model on the
same windows, so C's score stands for all three. Processor use is scaled up from 200 (A, B) and 240 (D) phones.

## Which to choose
1. **Start with C.** It is the cheapest to run and the most private, and it keeps working without a connection.
2. **Add D's five models on the phone** if +0.03 macro-F1 is worth a 4.2 MB download. This is provisional: their speed is measured on a laptop and only
   estimated for a phone.
3. **Choose B** when the raw data itself is needed and none may be lost: to improve the model, or for a study. C and D give that up.
4. **Choose A** for the same need when losing recent history in a crash is acceptable. It has one part instead of four.

## What I would remove
- **D's server.** It gives the same gain as running the models on the phone, but sends 70% as much as streaming everything in the same
  number format, and still has to be operated. It would earn its place with a model too big for a phone. The code stays, switched off
  unless the page is opened with `?ask`, because it is what the comparison rests on.
- **B's log and workers, if phones run the model.** Changes of activity already bypass both and go straight to the database.

## Limits
- **D's gain depends on how the phone is worn.** Turned to random angles it was +0.009 [-0.003, 0.021], which may be nothing.
- **All designs share the phone model's faults:** no "none of these" answer, and sitting mixed up with standing.
- **C and D are a web page**, which stops when the screen locks. All-day use needs a native app.
- **Battery use is not measured** for any design. It could change the choice between C and D.
- **Not tested:** iPhones, several server machines, real mobile networks.
