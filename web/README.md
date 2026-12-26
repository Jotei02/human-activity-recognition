---
title: What am I doing?
emoji: 🚶
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

Recognises walking, stairs, sitting, standing and cycling from a phone's motion sensors. The model runs in the browser and nothing is sent anywhere.

Plain HTML and JavaScript, no libraries. `model.bin` is the project's XGBoost model (`scripts/export_web.py`).
`sample.bin` is an excerpt of the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (Reyes-Ortiz et al., CC BY 4.0).
