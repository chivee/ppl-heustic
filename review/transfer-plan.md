## Walker2d transfer, fixed before measuring returns

Audit f01af16142d1988925ec2e78d6c61c03f7082082, experiment 4A. Reuse upstream
Gymnasium environment, wrappers, run_episode and EnvPool Walker2d v2 controller.
Adapt the observation model and fallback only. Freeze Adaptive from project
5c980c4 and the observation adapter for all policies, seeds and conditions.
No condition ID, true state, seed, reward, extra simulator or across-episode memory
is exposed to the policy. All comparisons use paired 1,000-step returns.
Use original seeds 100–109 for comparison and fresh 51001–51064 for replication.
Main comparison: noise 0.05 versus raw policy. Report nominal, delay and combined
too, and all controls. Check the audit's 90% nominal guardrail. Inspect paired
bootstrap intervals across seeds. Do not count gains over raw as an effect of
adaptive inference unless they also exceed simpler alternatives. No RL rerun.

## Exploratory revision

After observing the first ten public seeds of the first adapter (notably the
combined shift regression), explore ten channel-mask / observation-gain pairs
with seeds 0, 1, 2. Config 1 (height only, gain 0.35) had the highest average
over the three shifted development conditions and retained nominal performance.
Freeze it before running 62001–62064, disjoint from all previous seeds. This
revision is exploratory. Retain all outcomes of both adapters.
