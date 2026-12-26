# My activity model worked in the lab. On other phones it scored 0.12.

I built a service that tells what a person is doing (walking, taking the stairs, sitting, standing) from the motion
sensors in their phone. On its own test data it scored 0.76 out of 1. Then I gave it recordings from other phones, and
it scored 0.12. It mostly answered "lying down".

I rebuilt it, and then built the system around it four different ways to answer a second question: where should a
model like this run?

![The phone page playing a recording. Filled blocks are answers the model is sure of, hollow ones are not. The black line is what the person was really doing.](demo.gif)

*The finished page playing a recording at twice normal speed, mistakes included.
[Try it on your phone](https://jotei02-activity-on-your-phone.static.hf.space): the model runs in the browser and sends nothing.*

The scores here are macro-F1: how well the model does on each activity, averaged, where 1 is perfect.

## Why it failed

In the lab dataset, everyone wore the phone in the same position. My 13 features were mostly averages per sensor axis,
which largely record how the phone is tilted. Tilt it another way and the model sees something it has never seen.
Turning the new recordings by the best right angle brought the score back to 0.55, so much of the damage was the angle alone.

## The test that changed my choice of model

I moved to a public dataset with nine people and several phone models, and compared eight models.

**Splitting the data at random would have fooled me.** Six of the eight scored 0.98 or more, because each person's steps were in
both the training and the test data. On people and phones they had never seen, the same eight scored 0.67 to 0.79.

**A neural network led the first comparison.** Then I turned every test recording to a random angle, and it fell from 0.79
to 0.19. So I built features that don't depend on the angle. Decision trees using them scored 0.79 either way, and those are what I shipped.

The new model scores 0.82 on new people and phones when it averages its last three answers. On the original lab
dataset, which it never trained on, it scores 0.81.

## Four places to run it

| | Single server | Pipeline | Phone | Phone + second opinion |
|---|---:|---:|---:|---:|
| Score on 30 new people | 0.82 | 0.82 | 0.82 | **0.85** |
| Sent per hour of use | 11 MB | 11 MB | **10 KB** | 10 KB, or 1.5 MB with a server |
| When the server crashes | loses recent predictions | loses nothing | keeps answering | keeps answering |

**Single server.** One process with everything in memory. When I killed it mid-run, 840 to 1,440 of 2,280 predictions were gone.

**Pipeline.** A gateway, a log, workers and a database. It lost nothing, whichever part I killed. That cost about 60% more
processor time and three more parts to run. It did not recover any faster.

**Phone.** The model is small enough to run in a web page, in about 15 lines of JavaScript. The page sends only changes of activity.

**Phone with a second opinion.** When the phone is unsure, five more models look at the same data. I built this with a
server first. Then I ran the same five models in the browser and got the same gain, while the server version had to
receive 1.5 MB of motion data an hour.

**I would run it on the phone.** I would add a server only if the raw data itself were needed, for example to improve
the model.

## What went wrong along the way

**"Stored" did not mean stored.** The pipeline tells the phone its data is safe once the log confirms it. The first time I killed
the log, confirmed data was missing. Its Docker image confirms data before writing it to disk, unless told not to. I only
found out because the test counted every prediction.

**The lost data that wasn't lost.** Load tests sometimes dropped 4 to 5% of windows for no visible reason. My load generator
stamped data when it was *sent*, so a one-second pause in the generator looked like a one-second hole in the sensor. That
reproduces the fault, though I can't prove it caused the original runs.

**It sees cyclists who aren't there.** On a real phone it recognised all five activities I tried. Between them it sometimes
showed "cycling", probably while I was handling the phone. It has no way to say "none of these". I trained two versions that did, but
they hid 13 to 23% of real activity, so I kept the fault and wrote it down.

## What to keep in mind

- The model was trained on nine people, so the uncertainty is wide: 0.82 could be anywhere from 0.77 to 0.86.
- I turned the phones by calculation. Loose pockets and hands also change the movement, and I haven't tested them.
- One person has tried it on one real phone. That is a check that it works, not a score.
- The second opinion helps much less, perhaps not at all, when the phone is worn at another angle. I have not yet timed its
  models on a real phone.
- I did not measure battery use.

## What I learned

1. Test on data collected by someone else, on other devices, before believing a score.
2. Ask what a model could be relying on, then break exactly that. One test reversed my choice.
3. Kill the parts of a system that promises to survive it, and count what comes out.

The code, the measurements and a log of every decision are in the
[repository](https://github.com/Jotei02/human-activity-recognition). The full comparison of the four designs is in the
[design page](design.md).

*Data: [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and
[HHAR](https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition), both CC BY 4.0.*
