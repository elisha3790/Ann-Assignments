# Facts for the Gap Analysis (auto-generated - interpret them in your own words)

- Highest PR-AUC: **mlp** (0.7753); lowest: **tabnet** (0.4780).
- Lowest fraud recall: **tabnet** (0.558); lowest fraud precision: **tabnet** (0.446).
- Most missed frauds (FN): **tabnet** (23); most false alarms (FP): **tabnet** (36).
- Slowest: **tabnet** (2.795 ms/sample); largest: **resmlp** (0.105 M params).
- Accuracy ranges only 0.9986-0.9996, which hides the differences visible in PR-AUC (0.478-0.775).
- Report the PR-AUC 95% bootstrap CIs: if they overlap, the models are statistically hard to separate (the test set contains very few frauds).
