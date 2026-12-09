# Reinforcement learning

Notes on lecture 8 (Christos Evripidou, 23 July 2026). No project of mine
uses reinforcement learning; in class we formulated a control task as an RL
problem (I chose building temperature control).

## The idea

**Reinforcement learning (RL)** is learning to take a *sequence* of decisions
from a single number of feedback, the *reward*. Nobody shows the learner the
right action, as in supervised learning. It tries actions, sees what reward
follows, and gradually prefers what worked.

Two things make this harder than supervised learning:

* **Delayed consequences.** An action can look good now and cause trouble
  later (opening a valve empties the tank an hour afterwards).
* **Exploration versus exploitation.** To find better actions the learner
  must sometimes try something it currently believes is worse.

A first, simpler setting is the **bandit**: several options, each with an
unknown average payoff, and no state that changes. It isolates the
exploration problem.

## The vocabulary

The learner is the **agent**; everything else is the **environment**. They
interact in a loop:

```text
          action
 agent ───────────► environment
   ▲                    │
   └──── state, reward ◄┘
```

| Term | Meaning | Process-control equivalent |
|---|---|---|
| state | what the agent knows about the situation | measured variables |
| action | what it can do | manipulated variables |
| reward | a number saying how good the last step was | negative of the cost (off-spec product, energy used) |
| policy | the rule from state to action | the control law |
| return | the sum of future rewards, usually discounted | the objective over the horizon |

A **Markov decision process (MDP)** is the formal version. "Markov" means
the current state contains everything needed to predict what comes next.
If the measurements do not contain enough, the state is not Markov and
learning suffers; this is one of the most common reasons an RL project fails.

**Discounting** weights a reward received later a little less than one
received now, with a factor between 0 and 1 per step.

## Value functions and the Bellman idea

A **value function** predicts the return from a state if a given policy is
followed. The **Q-function** does the same for a state *and* a first action.

The **Bellman equation** is one sentence: *the value of now equals the
reward now plus the (discounted) value of where I end up*. It turns a
long-horizon problem into a one-step relation that can be learned from
individual transitions.

## Families of methods

* **Value-based** methods learn a value or Q-function, then act by picking
  the action with the highest value. **Q-learning** updates its estimate
  after every single step, moving it towards "reward plus best value of the
  next state". Monte Carlo methods instead wait for the end of an episode
  and average the returns actually obtained.
* **Policy-based** methods adjust the policy directly.
* **Actor-critic** methods do both: the *actor* is the policy and the
  *critic* is a value function that tells the actor whether its action was
  better or worse than expected.

Neural networks made RL practical for large problems by replacing tables of
values with learned functions.

## Describing an RL problem

| Question | Options |
|---|---|
| May the learner collect new experience? | *online* (yes) or *offline* (only a fixed, logged dataset) |
| Was the data produced by the policy being learned? | *on-policy* or *off-policy* |
| Is a model of the environment known or learned? | *model-based* (plan with it) or *model-free* |
| Does the observation contain the whole state? | MDP or partially observable |
| Are actions a few choices or continuous values? | discrete or continuous |

For a real plant the first row matters most. Exploring on a running reactor
is rarely acceptable, so the realistic routes are offline RL from historical
data or learning inside a simulator first.

## Practical advice from the lecture

1. Define the problem carefully: state, actions, reward, horizon, constraints.
2. Build simple baselines first (a rule of thumb, a classical controller).
3. Check the data before learning from it.
4. Report learning curves *and* the real task metric, over several seeds.
5. Test under changed conditions before trusting the policy.

Typical causes of failure: a state that is not Markov, a reward that can be
"gamed" (high reward without doing the intended task), a decision frequency
or horizon that does not match the process, comparison against weak
baselines only, and reporting the best seed.

## How it relates to the rest of the repository

* Model predictive control (MPC) solves a similar problem with an explicit
  model and an optimiser at every step; RL learns the decision rule instead.
  The forecasting model of project 01 is the kind of model an MPC or a
  model-based RL agent would use to look ahead.
* The advice on seeds and baselines is the same discipline applied in both
  projects: persistence as the baseline in project 01, three seeds reported
  for the autoencoder in project 02.
