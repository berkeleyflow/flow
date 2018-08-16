"""
A solution should include:
    1. Benchmark scenario;
    2. get_actions() method;
    3. get_states() method.
"""

# Specify benchmark scenario below.
BENCHMARK = "figureeight0"

# Specify get_action() method below.
def get_actions(state):
   return [1]

# Specify get_state() method below.
def get_states(env,**kwargs):
   return [env.vehicles.get_speed("rl_0")]
