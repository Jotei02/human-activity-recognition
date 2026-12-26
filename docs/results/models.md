# Which model works on people and phones it has never seen?

HHAR phones, 9 people, windows of 2.56 s. Nine folds hold out three people and one phone model together; three
training seeds. Made by `training/crossval.py` and `training/summarise.py` on Kaggle CPUs.

- `mlp`, `xgb`: the 13 features the service uses today. `xgb_rich`: 354 features. `xgb_rich_upright`: the 159 of
  those that do not depend on the phone's angle. `cnn_rot`: trained on randomly turned windows. `cnn_upright`:
  a CNN on movement along and across gravity.
- `turned` is `new_person_phone` with every window turned to a random angle, by calculation, not by real wear.
- Order of work: `mlp`, `xgb`, `cnn`, `cnn_rot` and `cnn_gru` were compared first, with one seed. The `turned`
  test, the seeds, `cnn_upright` and the two rich feature sets were added after seeing those results.
- Intervals cover differences between the nine people. No model was tuned.
### new_person

| model | macro-F1 [95% CI] | accuracy | calibration error | accuracy on the surest 80% |
|---|---|---|---|---|
| mlp | 0.709 [0.576, 0.832] | 0.741 | 0.155 | 0.792 |
| xgb | 0.700 [0.571, 0.822] | 0.731 | 0.130 | 0.797 |
| xgb_rich | 0.806 [0.698, 0.906] | 0.828 | 0.092 | 0.891 |
| xgb_rich_upright | 0.829 [0.772, 0.880] | 0.844 | 0.067 | 0.904 |
| cnn | 0.813 [0.717, 0.901] | 0.826 | 0.114 | 0.879 |
| cnn_rot | 0.741 [0.681, 0.791] | 0.764 | 0.129 | 0.810 |
| cnn_gru | 0.771 [0.676, 0.862] | 0.791 | 0.144 | 0.834 |
| cnn_upright | 0.791 [0.751, 0.824] | 0.804 | 0.077 | 0.872 |

Macro-F1 differences on new_person, paired by person:

| pair | difference [95% CI] | people better |
|---|---|---|
| xgb − mlp | -0.009 [-0.080, +0.048] | 4/9 |
| xgb_rich − mlp | +0.097 [+0.019, +0.160] | 7/9 |
| xgb_rich − xgb | +0.106 [+0.067, +0.147] | 9/9 |
| xgb_rich_upright − mlp | +0.120 [+0.018, +0.239] | 7/9 |
| xgb_rich_upright − xgb | +0.129 [+0.032, +0.239] | 8/9 |
| xgb_rich_upright − xgb_rich | +0.023 [-0.052, +0.111] | 3/9 |
| cnn − mlp | +0.105 [+0.058, +0.150] | 7/9 |
| cnn − xgb | +0.114 [+0.056, +0.173] | 8/9 |
| cnn − xgb_rich | +0.008 [-0.032, +0.056] | 4/9 |
| cnn − xgb_rich_upright | -0.016 [-0.103, +0.046] | 6/9 |
| cnn_rot − mlp | +0.032 [-0.083, +0.164] | 4/9 |
| cnn_rot − xgb | +0.041 [-0.066, +0.162] | 4/9 |
| cnn_rot − xgb_rich | -0.065 [-0.145, +0.035] | 2/9 |
| cnn_rot − xgb_rich_upright | -0.088 [-0.107, -0.068] | 0/9 |
| cnn_rot − cnn | -0.073 [-0.149, +0.025] | 2/9 |
| cnn_gru − mlp | +0.062 [+0.009, +0.112] | 7/9 |
| cnn_gru − xgb | +0.071 [+0.032, +0.116] | 8/9 |
| cnn_gru − xgb_rich | -0.034 [-0.072, +0.003] | 2/9 |
| cnn_gru − xgb_rich_upright | -0.058 [-0.141, +0.005] | 4/9 |
| cnn_gru − cnn | -0.042 [-0.067, -0.017] | 1/9 |
| cnn_gru − cnn_rot | +0.031 [-0.064, +0.108] | 6/9 |
| cnn_upright − mlp | +0.082 [-0.037, +0.221] | 5/9 |
| cnn_upright − xgb | +0.091 [-0.033, +0.227] | 6/9 |
| cnn_upright − xgb_rich | -0.015 [-0.119, +0.102] | 3/9 |
| cnn_upright − xgb_rich_upright | -0.038 [-0.079, +0.005] | 2/9 |
| cnn_upright − cnn | -0.023 [-0.109, +0.082] | 2/9 |
| cnn_upright − cnn_rot | +0.050 [+0.010, +0.092] | 6/9 |
| cnn_upright − cnn_gru | +0.019 [-0.068, +0.122] | 3/9 |

### new_person_phone

| model | macro-F1 [95% CI] | accuracy | calibration error | accuracy on the surest 80% |
|---|---|---|---|---|
| mlp | 0.677 [0.538, 0.802] | 0.721 | 0.171 | 0.771 |
| xgb | 0.665 [0.527, 0.795] | 0.703 | 0.147 | 0.764 |
| xgb_rich | 0.791 [0.677, 0.899] | 0.820 | 0.106 | 0.878 |
| xgb_rich_upright | 0.793 [0.745, 0.838] | 0.810 | 0.074 | 0.870 |
| cnn | 0.786 [0.671, 0.893] | 0.811 | 0.134 | 0.857 |
| cnn_rot | 0.710 [0.645, 0.768] | 0.740 | 0.129 | 0.788 |
| cnn_gru | 0.743 [0.628, 0.855] | 0.776 | 0.152 | 0.819 |
| cnn_upright | 0.732 [0.685, 0.771] | 0.763 | 0.115 | 0.846 |

Macro-F1 differences on new_person_phone, paired by person:

| pair | difference [95% CI] | people better |
|---|---|---|
| xgb − mlp | -0.012 [-0.067, +0.036] | 5/9 |
| xgb_rich − mlp | +0.114 [+0.044, +0.172] | 7/9 |
| xgb_rich − xgb | +0.127 [+0.084, +0.169] | 9/9 |
| xgb_rich_upright − mlp | +0.117 [+0.009, +0.242] | 7/9 |
| xgb_rich_upright − xgb | +0.129 [+0.017, +0.251] | 7/9 |
| xgb_rich_upright − xgb_rich | +0.002 [-0.084, +0.101] | 3/9 |
| cnn − mlp | +0.109 [+0.067, +0.147] | 8/9 |
| cnn − xgb | +0.121 [+0.083, +0.163] | 9/9 |
| cnn − xgb_rich | -0.005 [-0.041, +0.036] | 4/9 |
| cnn − xgb_rich_upright | -0.007 [-0.111, +0.078] | 6/9 |
| cnn_rot − mlp | +0.033 [-0.075, +0.162] | 5/9 |
| cnn_rot − xgb | +0.045 [-0.058, +0.168] | 3/9 |
| cnn_rot − xgb_rich | -0.081 [-0.161, +0.018] | 2/9 |
| cnn_rot − xgb_rich_upright | -0.084 [-0.113, -0.052] | 1/9 |
| cnn_rot − cnn | -0.076 [-0.160, +0.028] | 2/9 |
| cnn_gru − mlp | +0.067 [+0.022, +0.108] | 7/9 |
| cnn_gru − xgb | +0.079 [+0.046, +0.111] | 9/9 |
| cnn_gru − xgb_rich | -0.048 [-0.078, -0.016] | 1/9 |
| cnn_gru − xgb_rich_upright | -0.050 [-0.150, +0.039] | 4/9 |
| cnn_gru − cnn | -0.043 [-0.062, -0.020] | 2/9 |
| cnn_gru − cnn_rot | +0.034 [-0.067, +0.113] | 7/9 |
| cnn_upright − mlp | +0.055 [-0.070, +0.201] | 4/9 |
| cnn_upright − xgb | +0.067 [-0.060, +0.213] | 5/9 |
| cnn_upright − xgb_rich | -0.059 [-0.171, +0.066] | 3/9 |
| cnn_upright − xgb_rich_upright | -0.061 [-0.108, -0.016] | 2/9 |
| cnn_upright − cnn | -0.054 [-0.157, +0.068] | 2/9 |
| cnn_upright − cnn_rot | +0.022 [-0.026, +0.076] | 4/9 |
| cnn_upright − cnn_gru | -0.011 [-0.117, +0.109] | 4/9 |

### turned

| model | macro-F1 [95% CI] | accuracy | calibration error | accuracy on the surest 80% |
|---|---|---|---|---|
| mlp | 0.220 [0.198, 0.241] | 0.253 | 0.597 | 0.252 |
| xgb | 0.359 [0.309, 0.407] | 0.383 | 0.316 | 0.401 |
| xgb_rich | 0.517 [0.449, 0.584] | 0.533 | 0.219 | 0.571 |
| xgb_rich_upright | 0.793 [0.745, 0.838] | 0.810 | 0.074 | 0.870 |
| cnn | 0.187 [0.179, 0.196] | 0.212 | 0.616 | 0.212 |
| cnn_rot | 0.682 [0.640, 0.719] | 0.696 | 0.063 | 0.747 |
| cnn_gru | 0.168 [0.161, 0.175] | 0.205 | 0.405 | 0.217 |
| cnn_upright | 0.732 [0.685, 0.771] | 0.763 | 0.115 | 0.846 |

Macro-F1 differences on turned, paired by person:

| pair | difference [95% CI] | people better |
|---|---|---|
| xgb − mlp | +0.139 [+0.106, +0.174] | 9/9 |
| xgb_rich − mlp | +0.297 [+0.244, +0.354] | 9/9 |
| xgb_rich − xgb | +0.158 [+0.135, +0.184] | 9/9 |
| xgb_rich_upright − mlp | +0.573 [+0.534, +0.609] | 9/9 |
| xgb_rich_upright − xgb | +0.434 [+0.396, +0.473] | 9/9 |
| xgb_rich_upright − xgb_rich | +0.277 [+0.223, +0.327] | 9/9 |
| cnn − mlp | -0.032 [-0.055, -0.009] | 2/9 |
| cnn − xgb | -0.172 [-0.218, -0.123] | 0/9 |
| cnn − xgb_rich | -0.329 [-0.393, -0.265] | 0/9 |
| cnn − xgb_rich_upright | -0.606 [-0.651, -0.558] | 0/9 |
| cnn_rot − mlp | +0.462 [+0.430, +0.492] | 9/9 |
| cnn_rot − xgb | +0.323 [+0.286, +0.358] | 9/9 |
| cnn_rot − xgb_rich | +0.165 [+0.115, +0.214] | 9/9 |
| cnn_rot − xgb_rich_upright | -0.111 [-0.129, -0.094] | 0/9 |
| cnn_rot − cnn | +0.495 [+0.453, +0.533] | 9/9 |
| cnn_gru − mlp | -0.052 [-0.071, -0.032] | 0/9 |
| cnn_gru − xgb | -0.191 [-0.238, -0.143] | 0/9 |
| cnn_gru − xgb_rich | -0.349 [-0.416, -0.283] | 0/9 |
| cnn_gru − xgb_rich_upright | -0.625 [-0.669, -0.577] | 0/9 |
| cnn_gru − cnn | -0.020 [-0.027, -0.012] | 0/9 |
| cnn_gru − cnn_rot | -0.514 [-0.551, -0.472] | 0/9 |
| cnn_upright − mlp | +0.512 [+0.480, +0.544] | 9/9 |
| cnn_upright − xgb | +0.373 [+0.338, +0.413] | 9/9 |
| cnn_upright − xgb_rich | +0.215 [+0.162, +0.273] | 9/9 |
| cnn_upright − xgb_rich_upright | -0.061 [-0.108, -0.016] | 2/9 |
| cnn_upright − cnn | +0.545 [+0.495, +0.588] | 9/9 |
| cnn_upright − cnn_rot | +0.050 [+0.013, +0.088] | 8/9 |
| cnn_upright − cnn_gru | +0.564 [+0.517, +0.605] | 9/9 |

### watch

| model | macro-F1 [95% CI] | accuracy | calibration error | accuracy on the surest 80% |
|---|---|---|---|---|
| mlp | 0.128 [0.098, 0.159] | 0.205 | 0.684 | 0.208 |
| xgb | 0.243 [0.192, 0.300] | 0.276 | 0.347 | 0.284 |
| xgb_rich | 0.258 [0.165, 0.352] | 0.327 | 0.373 | 0.344 |
| xgb_rich_upright | 0.466 [0.410, 0.515] | 0.479 | 0.283 | 0.516 |
| cnn | 0.160 [0.115, 0.213] | 0.243 | 0.594 | 0.252 |
| cnn_rot | 0.322 [0.258, 0.387] | 0.376 | 0.337 | 0.377 |
| cnn_gru | 0.129 [0.103, 0.161] | 0.208 | 0.468 | 0.204 |
| cnn_upright | 0.378 [0.325, 0.424] | 0.435 | 0.374 | 0.451 |

Macro-F1 differences on watch, paired by person:

| pair | difference [95% CI] | people better |
|---|---|---|
| xgb − mlp | +0.115 [+0.065, +0.170] | 9/9 |
| xgb_rich − mlp | +0.130 [+0.025, +0.229] | 7/9 |
| xgb_rich − xgb | +0.015 [-0.062, +0.086] | 5/9 |
| xgb_rich_upright − mlp | +0.338 [+0.265, +0.398] | 9/9 |
| xgb_rich_upright − xgb | +0.223 [+0.176, +0.270] | 9/9 |
| xgb_rich_upright − xgb_rich | +0.208 [+0.153, +0.264] | 9/9 |
| cnn − mlp | +0.032 [-0.011, +0.073] | 5/9 |
| cnn − xgb | -0.083 [-0.171, +0.000] | 3/9 |
| cnn − xgb_rich | -0.098 [-0.226, +0.039] | 3/9 |
| cnn − xgb_rich_upright | -0.305 [-0.397, -0.201] | 0/9 |
| cnn_rot − mlp | +0.193 [+0.121, +0.266] | 9/9 |
| cnn_rot − xgb | +0.079 [+0.014, +0.150] | 6/9 |
| cnn_rot − xgb_rich | +0.064 [-0.006, +0.129] | 7/9 |
| cnn_rot − xgb_rich_upright | -0.144 [-0.182, -0.100] | 0/9 |
| cnn_rot − cnn | +0.161 [+0.060, +0.251] | 7/9 |
| cnn_gru − mlp | +0.000 [-0.027, +0.028] | 4/9 |
| cnn_gru − xgb | -0.114 [-0.177, -0.059] | 0/9 |
| cnn_gru − xgb_rich | -0.129 [-0.234, -0.019] | 2/9 |
| cnn_gru − xgb_rich_upright | -0.337 [-0.402, -0.262] | 0/9 |
| cnn_gru − cnn | -0.032 [-0.064, -0.002] | 3/9 |
| cnn_gru − cnn_rot | -0.193 [-0.262, -0.119] | 1/9 |
| cnn_upright − mlp | +0.250 [+0.179, +0.313] | 9/9 |
| cnn_upright − xgb | +0.135 [+0.084, +0.184] | 9/9 |
| cnn_upright − xgb_rich | +0.120 [+0.047, +0.194] | 6/9 |
| cnn_upright − xgb_rich_upright | -0.088 [-0.110, -0.066] | 0/9 |
| cnn_upright − cnn | +0.218 [+0.116, +0.305] | 7/9 |
| cnn_upright − cnn_rot | +0.056 [+0.007, +0.104] | 7/9 |
| cnn_upright − cnn_gru | +0.249 [+0.179, +0.310] | 9/9 |

### F1 by activity (new_person_phone, all windows pooled)

| model | walk | stairsup | stairsdown | sit | stand | bike |
|---|---|---|---|---|---|---|
| mlp | 0.752 | 0.598 | 0.622 | 0.797 | 0.815 | 0.714 |
| xgb | 0.722 | 0.587 | 0.637 | 0.772 | 0.814 | 0.706 |
| xgb_rich | 0.932 | 0.755 | 0.805 | 0.799 | 0.812 | 0.838 |
| xgb_rich_upright | 0.914 | 0.721 | 0.748 | 0.770 | 0.748 | 0.929 |
| cnn | 0.921 | 0.872 | 0.826 | 0.726 | 0.755 | 0.829 |
| cnn_rot | 0.871 | 0.776 | 0.665 | 0.643 | 0.606 | 0.912 |
| cnn_gru | 0.886 | 0.824 | 0.813 | 0.731 | 0.722 | 0.755 |
| cnn_upright | 0.928 | 0.844 | 0.824 | 0.542 | 0.539 | 0.946 |

### What a random split would have claimed

| model | random split of windows, macro-F1 | new person and new phone |
|---|---|---|
| mlp | 0.986 | 0.677 |
| xgb | 0.992 | 0.665 |
| xgb_rich | 0.998 | 0.791 |
| xgb_rich_upright | 0.993 | 0.793 |
| cnn | 0.998 | 0.786 |
| cnn_rot | 0.835 | 0.710 |
| cnn_gru | 0.996 | 0.743 |
| cnn_upright | 0.944 | 0.732 |
