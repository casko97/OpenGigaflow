"""Safety-cost outputs through the compiled Drive extension."""

import numpy as np

from opengigaflow.ocean.drive.drive import Drive


def _env():
    return Drive(
        num_agents=2,
        min_agents_per_env=2,
        max_agents_per_env=2,
        num_maps=1,
        map_dir="opengigaflow/resources/carla",
        scenario_length=20,
        resample_frequency=0,
        termination_mode=False,
        collision_behavior="ignore",
        offroad_behavior="ignore",
        traffic_lights_enabled=False,
        stop_signs_enabled=False,
    )


def _set_states(env, agent_ids, x, y, z, heading):
    count = len(agent_ids)
    env.set_agent_states(
        np.asarray(agent_ids, dtype=np.int32),
        np.asarray(x, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(z, dtype=np.float32),
        np.asarray(heading, dtype=np.float32),
        np.zeros(count, dtype=np.float32),
        np.zeros(count, dtype=np.float32),
        np.zeros(count, dtype=np.float32),
        np.zeros(count, dtype=np.float32),
    )


def test_collision_writes_binary_safety_cost_without_changing_reward_contract():
    env = _env()
    try:
        env.reset(seed=7)
        states = env.get_global_agent_state()
        _set_states(
            env,
            np.arange(env.num_agents, dtype=np.int32),
            [states["x"][0], states["x"][0]],
            [states["y"][0], states["y"][0]],
            [states["z"][0], states["z"][0]],
            [states["heading"][0], states["heading"][0]],
        )

        _, rewards, _, _, _ = env.step(np.zeros((2, 2), dtype=np.float32))

        np.testing.assert_array_equal(env.safety_costs, np.ones(2, dtype=np.float32))
        np.testing.assert_array_equal(env.safety_collisions, np.ones(2, dtype=np.float32))
        np.testing.assert_array_equal(env.safety_offroads, np.zeros(2, dtype=np.float32))
        np.testing.assert_array_equal(env.safety_active_hazards, np.ones(2, dtype=np.float32))
        assert np.all(rewards < 0.0)
    finally:
        env.close()


def test_offroad_writes_binary_safety_cost():
    env = _env()
    try:
        env.reset(seed=11)
        states = env.get_global_agent_state()
        _set_states(
            env,
            [0],
            [states["x"][0] + 1_000_000.0],
            [states["y"][0] + 1_000_000.0],
            [states["z"][0]],
            [states["heading"][0]],
        )

        env.step(np.zeros((2, 2), dtype=np.float32))

        assert env.safety_costs[0] == 1.0
        assert env.safety_offroads[0] == 1.0
        assert env.safety_active_hazards[0] == 1.0
        assert env.safety_costs[1] in (0.0, 1.0)
    finally:
        env.close()


def test_reset_clears_active_hazards_from_the_prior_episode():
    env = _env()
    try:
        env.reset(seed=13)
        states = env.get_global_agent_state()
        _set_states(
            env,
            [0],
            [states["x"][0] + 1_000_000.0],
            [states["y"][0] + 1_000_000.0],
            [states["z"][0]],
            [states["heading"][0]],
        )

        env.step(np.zeros((2, 2), dtype=np.float32))
        assert env.safety_active_hazards[0] == 1.0

        env.reset(seed=13)
        np.testing.assert_array_equal(env.safety_active_hazards, np.zeros(2, dtype=np.float32))
        np.testing.assert_array_equal(env.safety_offroads, np.zeros(2, dtype=np.float32))
    finally:
        env.close()
