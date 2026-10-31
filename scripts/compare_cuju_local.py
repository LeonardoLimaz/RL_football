"""Run upstream comparison with a Gym 0.23 registry compatibility shim only.

Gym 0.23 EnvSpecTree.get raises NameNotFound for missing IDs, while cuju 0.1.0
expects dict.get semantics. No simulation, reward or observation code is changed.
"""
import runpy
import gym

registry = gym.envs.registration.registry.env_specs
original_get = registry.get


def registry_get(name, default=None):
    try:
        return original_get(name, default)
    except gym.error.Error:
        return default


registry.get = registry_get
runpy.run_path('logs/reference-cuju/compare_with_grf.py', run_name='__main__')
