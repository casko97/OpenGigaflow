#include "include/drive_fixture.h"
#include "include/test.h"

static int test_jerk_action_clipping(void) {
    srand(23);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->sim_speed_signed = env.base_max_speed_mps * 0.9f;
    agent->steering_angle = STEERING_LIMIT * 0.9f;
    ((float (*)[2]) env.actions)[0][0] = -10.0f; // large braking
    ((float (*)[2]) env.actions)[0][1] = -10.0f; // large steering
    move_dynamics(&env, 0, env.active_agent_indices[0]);
    EXPECT_TRUE(agent->accel_long >= ACCEL_LONG_LIMIT[0]);
    EXPECT_TRUE(agent->accel_lat <= ACCEL_LAT_LIMIT[1]);
    EXPECT_TRUE(agent->steering_angle <= STEERING_LIMIT);
    free_allocated(&env);
    return 0;
}

static int test_dynamics_stopped_agent_clears_motion(void) {
    Drive env = {0};
    Agent agent = drive_test_agent(5.0f, 3.0f, 0.5f);
    env.agents = &agent;
    env.dt = 0.1f;
    agent.stopped = 1;
    agent.sim_vx = 4.0f;
    update_agent_speed(&agent);
    agent.steering_angle = 0.3f;

    move_dynamics(&env, 0, 0);

    EXPECT_NEAR(agent.sim_vx, 0.0f, 1e-6f);
    EXPECT_NEAR(agent.sim_speed, 0.0f, 1e-6f);
    EXPECT_NEAR(agent.steering_angle, 0.0f, 1e-6f);
    return 0;
}

static int test_dynamics_removed_agent_invalidated(void) {
    Drive env = {0};
    Agent agent = drive_test_agent(5.0f, 3.0f, 0.5f);
    env.agents = &agent;
    env.dt = 0.1f;
    agent.removed = 1;

    move_dynamics(&env, 0, 0);

    EXPECT_EQ_INT(agent.sim_valid, 0);
    EXPECT_NEAR(agent.sim_x, INVALID_POSITION, 1e-3f);
    return 0;
}

// Braking to a standstill zeroes the acceleration but must report the driver's jerk
static int test_jerk_stop_reset_keeps_driver_jerk(void) {
    srand(29);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.dt = 0.3f;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 1.0f;
    float (*actions)[2] = (float (*)[2]) env.actions;
    const float stop_speed_mps = 0.3f;
    const float stop_accel_mps2 = -3.0f;
    const float jerk_actions[2] = {0.0f, JERK_LONG[1] / -JERK_LONG[0]}; // the second decodes to -4 m/s^3
    const float expected_jerk_mps3[2] = {0.0f, JERK_LONG[1]};
    const float jerk_tolerance_mps3[2] = {1e-6f, 1e-3f};
    for (int case_idx = 0; case_idx < 2; case_idx++) {
        agent->sim_vx = stop_speed_mps * agent->cos_heading;
        agent->sim_vy = stop_speed_mps * agent->sin_heading;
        update_agent_speed(agent);
        agent->accel_long = stop_accel_mps2;
        actions[0][0] = jerk_actions[case_idx];
        actions[0][1] = 0.0f;
        move_dynamics(&env, 0, env.active_agent_indices[0]);
        EXPECT_NEAR(agent->sim_speed, 0.0f, 1e-6f);
        EXPECT_NEAR(agent->accel_long, 0.0f, 1e-6f);
        EXPECT_NEAR(agent->jerk_long, expected_jerk_mps3[case_idx], jerk_tolerance_mps3[case_idx]);
    }
    free_allocated(&env);
    return 0;
}

static int test_per_agent_limits_bound_dynamics(void) {
    srand(31);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 1.0f;
    agent->limits.max_accel_mps2 = 1.0f;
    agent->limits.max_lat_accel_mps2 = 1.5f;
    agent->limits.max_steering_angle_rad = 0.2f;
    agent->limits.max_steering_rate_radps = 0.1f;
    agent->limits.max_jerk_accel_mps3 = 2.0f;
    float (*actions)[2] = (float (*)[2]) env.actions;
    actions[0][0] = 1.0f;
    actions[0][1] = 1.0f;
    move_dynamics(&env, 0, env.active_agent_indices[0]);
    EXPECT_NEAR(agent->jerk_long, 2.0f, 1e-4f);
    EXPECT_TRUE(fabsf(agent->steering_angle) <= 0.1f * env.dt + 1e-6f);
    for (int step = 0; step < 100; step++) {
        move_dynamics(&env, 0, env.active_agent_indices[0]);
        EXPECT_TRUE(agent->accel_long <= 1.0f + 1e-6f);
        EXPECT_TRUE(fabsf(agent->steering_angle) <= 0.2f + 1e-6f);
    }
    EXPECT_NEAR(agent->accel_long, 1.0f, 1e-4f);

    agent->limits.max_brake_mps2 = 2.0f;
    agent->limits.max_jerk_brake_mps3 = 50.0f;
    actions[0][0] = -1.0f;
    for (int step = 0; step < 10; step++) {
        move_dynamics(&env, 0, env.active_agent_indices[0]);
        EXPECT_TRUE(agent->accel_long >= -2.0f - 1e-6f);
    }
    free_allocated(&env);
    return 0;
}

static int test_unit_spread_draws_nothing(void) {
    Drive env = {0};
    drive_test_set_default_vehicle_types(&env);
    rng_seed(&env.rng_state, 7);
    Rng before = env.rng_state;
    Agent agent = {0};
    sample_control_limits(&env, &agent);
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof(Rng)) == 0);
    EXPECT_NEAR(agent.limits.max_brake_mps2, DEFAULT_CONTROL_LIMITS.max_brake_mps2, 0.0f);
    EXPECT_EQ_INT(sample_vehicle_type(&env), GENERIC_VEHICLE_TYPE_IDX);
    EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof(Rng)) == 0);
    return 0;
}

// spread scaling stays within [nominal / a, nominal * a] and below the obs-normalizer caps
static int test_spread_scales_around_nominal_within_caps(void) {
    Drive env = {0};
    drive_test_set_default_vehicle_types(&env);
    env.control_limit_scale_spread = 1.5f;
    rng_seed(&env.rng_state, 11);
    const ControlLimits *nominal = &env.vehicle_types[GENERIC_VEHICLE_TYPE_IDX].nominal_limits;
    int scaled_up_count = 0;
    for (int sample_idx = 0; sample_idx < 200; sample_idx++) {
        Agent agent = {0};
        sample_control_limits(&env, &agent);
        EXPECT_TRUE(agent.limits.max_accel_mps2 >= nominal->max_accel_mps2 / 1.5f - 1e-5f);
        EXPECT_TRUE(agent.limits.max_accel_mps2 <= nominal->max_accel_mps2 * 1.5f + 1e-5f);
        EXPECT_TRUE(agent.limits.max_brake_mps2 <= -ACCEL_LONG_LIMIT[0]);
        EXPECT_TRUE(agent.limits.max_steering_angle_rad <= STEERING_LIMIT);
        scaled_up_count += agent.limits.max_accel_mps2 > nominal->max_accel_mps2;
    }
    EXPECT_TRUE(scaled_up_count > 50 && scaled_up_count < 150);

    env.vehicle_randomization = 0;
    Agent agent = {0};
    sample_control_limits(&env, &agent);
    EXPECT_NEAR(agent.limits.max_accel_mps2, nominal->max_accel_mps2, 0.0f);
    return 0;
}

static int test_vehicle_type_follows_weights(void) {
    Drive env = {0};
    drive_test_set_default_vehicle_types(&env);
    VehicleType *rig = drive_test_add_rig_type(&env, 3.0f);
    rng_seed(&env.rng_state, 13);
    int rig_count = 0;
    const int sample_count = 4000;
    for (int sample_idx = 0; sample_idx < sample_count; sample_idx++) {
        rig_count += sample_vehicle_type(&env) == 1;
    }
    EXPECT_NEAR((float) rig_count / sample_count, 0.75f, 0.03f);

    env.vehicle_randomization = 0;
    EXPECT_EQ_INT(sample_vehicle_type(&env), GENERIC_VEHICLE_TYPE_IDX);
    rig->weight = 0.0f;
    env.vehicle_randomization = 1;
    EXPECT_EQ_INT(sample_vehicle_type(&env), GENERIC_VEHICLE_TYPE_IDX);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_jerk_action_clipping);
    RUN_TEST(test_dynamics_stopped_agent_clears_motion);
    RUN_TEST(test_dynamics_removed_agent_invalidated);
    RUN_TEST(test_jerk_stop_reset_keeps_driver_jerk);
    RUN_TEST(test_per_agent_limits_bound_dynamics);
    RUN_TEST(test_unit_spread_draws_nothing);
    RUN_TEST(test_spread_scales_around_nominal_within_caps);
    RUN_TEST(test_vehicle_type_follows_weights);
    return test_summary(failures);
}
