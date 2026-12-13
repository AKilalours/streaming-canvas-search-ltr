"""Real-traffic experiment analysis on the Open Bandit Dataset (ZOZOTOWN).

The Open Bandit Dataset holds two logs collected during one online A/B test on
the ZOZOTOWN fashion e-commerce site: a uniform Random policy and a Bernoulli
Thompson Sampling (BTS) policy, serving real users at the same time.

This package uses those logs for two things the simulated traffic in
``causal.traffic_simulator`` cannot provide:

1. A real online A/B readout (Random vs BTS click-through rate).
2. A ground-truth check of off-policy evaluation: estimate one policy's CTR
   from the *other* policy's logs, then compare with its observed online CTR.

Modules
-------
data            load the logs into numpy arrays
policies        action distributions of the evaluated policies
estimators      vectorized IPS / SNIPS / DM / DR with confidence intervals
reward_model    TensorFlow (Keras) click model used by DM and DR (optional dep)
"""

from causal.real_traffic._tf_first import load_tensorflow_first

# Must run before data.py imports pandas; see _tf_first.py.
load_tensorflow_first()
