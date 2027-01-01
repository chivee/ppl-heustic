# Evaluation plan fixed before scoring the new panel

## Paired cache history

Development used wave 20260611. The new panel uses upstream history/run.py unit with wave 20260821 and blocks 0 through 3071, in 64 groups of 48. Each independent group yields a pair of complementary streams. Draw a hidden cut uniformly from 12 through 36 using NumPy default_rng([20260822, group]). One stream retains the historical partition before the cut and changes it after, the other does the opposite. Each learner starts from scratch with no flags or communication between streams. Each block appears exactly once per world. Partitions and orientations are redrawn at every site. This adds temporal structure to the order of presentation, absent in an isolated-site evaluation.

The adaptive policy starts at the original 3:1 odds, tracks past retention evidence via a mixture of three symmetric Markov filters (switch probabilities 0.02, 0.10, 0.50, initially equal weight), and multiplies its predictive odds by 3 at decision time. Do not feed this preference back as evidence. Keep each budget independent. For each k=1..12 use only old and the first k paired observations, never outcomes on held-out contexts. Use the same k trials, contexts, 0.85/0.15 likelihood and decision threshold as the baseline. No test labels, clock, switch times, source/shift ID, shared cross-stream state, or extra probes.

Primary endpoints are mean unseen misses per 128 requests in kept and changed separately. Average within each k as upstream, then weight k and sites equally. Success requires both lower than original revise, with both paired two-sided 97.5% percentile intervals strictly positive for savings. Bootstrap whole groups (including both complementary trajectories, both worlds and all budgets), 10000 draws at seed 20260823. Also report fixed, fresh, other (uses the alternative archive), all paired baselines, previous 50% prior and an unweighted fixed-rate filter. Show no-switch, frequent-switch (1/8), independent (1/2), and reset-at-every-site controls. No selecting a method based on world. Secondary results are descriptive.

## Separate active queue task

Use the upstream extensions/activecache six-job task as a second check that does not require cross-site memory. Fixed first two jobs, only cost of selected action revealed. Compare to upstream choose on the same queue and the same eight out-of-queue test contexts. Report original r+ (old), r- (reverse) and six-alternative mean (moved), and total16 including the bill. Use archive 1 for development, archive 2 and a new seed for replication. Keep the two tasks' results separate.

Queue model locked after development on archive 1 only. Old feature mass 0.56,
reliability 0.85, terminal criterion 16 times mean out-of-queue expected
savings less 0.10 times the remaining observation bill. This is a planning
surrogate only. Report actual unseen, paid, and total16 without discounts.
Use the original cost cutoffs fitted on past.csv. Archive 2 uses 768 queues,
and replication starts at 87560000 with 8192 queues, disjoint from its
holdout starting at 87570000. Paired intervals condition on the benchmark's
fixed holdout cost table. No cross-queue memory.
