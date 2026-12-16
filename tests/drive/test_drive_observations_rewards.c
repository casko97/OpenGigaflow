#include "include/drive_fixture.h"
#include "include/test.h"

static int test_observation_size_formula(void) {
    Drive env = {0};
    env.num_goals = 3;
    env.reward_conditioning = 0;
    env.obs_slots_partners_n = 2;
    env.obs_slots_lane_kept = 5;
    env.obs_slots_boundary_kept = 7;
    env.obs_slots_traffic_controls_n = 4;
    int expected = EGO_FEATURES + 3 * GOAL_FEATURES + 2 * (PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES)
        + 5 * (LANE_FEATURES + LANE_SPEED_LIMIT_FEATURES) + 7 * BOUNDARY_FEATURES + 4 * TRAFFIC_CONTROL_FEATURES
        + OBS_VALID_COUNT_FEATURES;
    EXPECT_EQ_INT(compute_observation_size(&env), expected);

    env.reward_conditioning = 1;
    expected += NUM_REWARD_COEFS;
    EXPECT_EQ_INT(compute_observation_size(&env), expected);
    return 0;
}

static int check_lane_speed_limit_column(int lane_slots_kept, int boundary_slots_kept) {
    const float forced_limit_mps = 12.5f;
    srand(21);
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 4, 0);
    env.obs_slots_lane_kept = lane_slots_kept;
    env.obs_slots_boundary_kept = boundary_slots_kept;
    allocate(&env);
    c_reset(&env);

    int obs_size = compute_observation_size(&env);
    int lane_base = EGO_FEATURES + env.num_goals * GOAL_FEATURES + env.obs_slots_partners_n * PARTNER_ROW_FEATURES;
    for (int agent_idx = 0; agent_idx < env.active_agent_count; agent_idx++) {
        const float *obs = &env.observations[agent_idx * obs_size];
        int lane_count = (int) obs[obs_size - OBS_VALID_COUNT_FEATURES];
        EXPECT_TRUE(lane_count > 0);
        for (int row = 0; row < env.obs_slots_lane_kept; row++) {
            float limit_obs = obs[lane_base + row * LANE_ROW_FEATURES + LANE_FEATURES];
            EXPECT_TRUE(row < lane_count ? limit_obs > 0.0f : limit_obs == 0.0f);
        }
    }

    for (int road_idx = 0; road_idx < env.num_road_elements; road_idx++) {
        env.lane_speed_limit_mps[road_idx] = forced_limit_mps;
    }
    compute_observations(&env);
    for (int agent_idx = 0; agent_idx < env.active_agent_count; agent_idx++) {
        const float *obs = &env.observations[agent_idx * obs_size];
        int lane_count = (int) obs[obs_size - OBS_VALID_COUNT_FEATURES];
        for (int row = 0; row < env.obs_slots_lane_kept; row++) {
            float expected = row < lane_count ? forced_limit_mps / env.obs_norm_speed_mps : 0.0f;
            EXPECT_NEAR(obs[lane_base + row * LANE_ROW_FEATURES + LANE_FEATURES], expected, 1e-6f);
        }
    }

    free_allocated(&env);
    return 0;
}

static int test_lane_speed_limit_column(void) {
    EXPECT_EQ_INT(check_lane_speed_limit_column(32, 32), 0);
    // fewer kept than observed slots enables road dropout (buffered + subsampled rows)
    EXPECT_EQ_INT(check_lane_speed_limit_column(12, 16), 0);
    return 0;
}

static int test_observation_zero_fill_and_valid_counts(void) {
    srand(3);
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.obs_slots_partners_n = 4;
    env.obs_slots_lane_n = 8;
    env.obs_slots_boundary_n = 8;
    env.obs_slots_lane_kept = 4;
    env.obs_slots_boundary_kept = 4;
    env.obs_slots_traffic_controls_n = 2;
    allocate(&env);
    c_reset(&env);

    EXPECT_EQ_INT(env.active_agent_count, 1);
    int obs_size = compute_observation_size(&env);
    float *obs = env.observations;
    int partner_base = EGO_FEATURES + env.num_goals * GOAL_FEATURES;
    int road_base = partner_base + env.obs_slots_partners_n * PARTNER_ROW_FEATURES;
    int traffic_base
        = road_base + env.obs_slots_lane_kept * LANE_ROW_FEATURES + env.obs_slots_boundary_kept * BOUNDARY_FEATURES;
    int valid_base = obs_size - OBS_VALID_COUNT_FEATURES;

    EXPECT_NEAR(obs[valid_base + 2], 0.0f, 1e-5f);
    EXPECT_TRUE(obs[valid_base] >= 0.0f && obs[valid_base] <= (float) env.obs_slots_lane_kept);
    EXPECT_TRUE(obs[valid_base + 1] >= 0.0f && obs[valid_base + 1] <= (float) env.obs_slots_boundary_kept);
    EXPECT_TRUE(obs[valid_base + 3] >= 0.0f && obs[valid_base + 3] <= (float) env.obs_slots_traffic_controls_n);

    for (int i = 0; i < env.obs_slots_partners_n * PARTNER_ROW_FEATURES; i++) {
        EXPECT_NEAR(obs[partner_base + i], 0.0f, 1e-6f);
    }
    for (int i = traffic_base + (int) obs[valid_base + 3] * TRAFFIC_CONTROL_FEATURES; i < valid_base; i++) {
        EXPECT_NEAR(obs[i], 0.0f, 1e-6f);
    }

    free_allocated(&env);
    return 0;
}

static void init_reward_env(Drive *env, Agent *agent, Log *log, int *active, float *reward) {
    memset(env, 0, sizeof(*env));
    memset(agent, 0, sizeof(*agent));
    memset(log, 0, sizeof(*log));
    *agent = drive_test_agent(0.0f, 0.0f, 0.0f);
    active[0] = 0;
    env->agents = agent;
    env->active_agent_indices = active;
    env->logs = log;
    env->rewards = reward;
    env->active_agent_count = 1;
    env->dt = 0.1f;
    env->reward_goal = 2.0f;
    env->hazard_penalty_scale = 1.0f;
    env->simulation_mode = SIMULATION_MODE_GIGAFLOW;
    env->num_goals = 3;
    agent->goal_count = 3;
    env->compute_eval_metrics = 0;
    agent->reward_coefs[REWARD_COEF_COLLISION] = 3.0f;
    agent->reward_coefs[REWARD_COEF_OFFROAD] = 4.0f;
    agent->reward_coefs[REWARD_COEF_STOP_LINE] = 5.0f;
    agent->metrics_array[LANE_ANGLE_IDX] = 1.0f;
}

static int test_reward_excludes_hazard_terms(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};

    init_reward_env(&env, &agent, &log, active, reward);
    env.exclude_hazard_rewards = 1;
    agent.sim_speed = 10.0f;
    agent.metrics_array[COLLISION_IDX] = 1.0f;
    agent.metrics_array[OFFROAD_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], 0.0f, 1e-5f);
    EXPECT_NEAR(log.reward_collision, 0.0f, 1e-5f);
    EXPECT_NEAR(log.reward_offroad, 0.0f, 1e-5f);
    EXPECT_NEAR(log.collision_rate, 1.0f, 1e-5f);
    EXPECT_NEAR(log.offroad_rate, 1.0f, 1e-5f);
    return 0;
}

static int test_hazard_penalty_scale_multiplies_both_hazard_terms(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};

    init_reward_env(&env, &agent, &log, active, reward);
    env.hazard_penalty_scale = 4.0f;
    agent.sim_speed = 10.0f;
    agent.metrics_array[COLLISION_IDX] = 1.0f;
    agent.metrics_array[OFFROAD_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(log.reward_collision, -4.0f * (3.0f + 1.0f), 1e-5f);
    EXPECT_NEAR(log.reward_offroad, -4.0f * 4.0f, 1e-5f);
    EXPECT_NEAR(env.rewards[0], -32.0f, 1e-5f);
    return 0;
}

static int test_near_miss_penalty_charges_the_transient_risk_per_second(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};
    float costs[RISK_COMPONENT_COUNT] = {0};

    init_reward_env(&env, &agent, &log, active, reward);
    env.costs = costs;
    costs[RISK_LATENT_IDX] = 1.0f;
    costs[RISK_TRANSIENT_IDX] = 0.5f;
    compute_rewards(&env, 0);
    float reward_without_penalty = env.rewards[0];
    env.rewards[0] = 0.0f;
    env.near_miss_penalty_per_second = 2.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], reward_without_penalty - 2.0f * 0.1f * 0.5f, 1e-5f);
    return 0;
}

static void init_risk_env(
    Drive *env,
    Agent agents[2],
    int active[2],
    float costs[2 * RISK_COMPONENT_COUNT],
    float lead_x) {
    memset(env, 0, sizeof(*env));
    agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    agents[0].sim_vx = 10.0f;
    agents[1] = drive_test_agent(lead_x, 0.0f, 0.0f);
    active[0] = 0;
    active[1] = 1;
    memset(costs, 0, 2 * RISK_COMPONENT_COUNT * sizeof(float));
    env->agents = agents;
    env->active_agent_indices = active;
    env->active_agent_count = 2;
    env->num_agents = 2;
    env->costs = costs;
    env->risk_costs_enabled = 1;
    env->risk_ttc_threshold_seconds = 1.5f;
    env->risk_ttc_warning_seconds = 3.0f;
    env->risk_proximity_distance_m = 4.0f;
}

static void step_near_miss(Drive *env, Agent agents[2], float lead_x, bool collided) {
    agents[1].sim_x = lead_x;
    agents[0].metrics_array[COLLISION_IDX] = collided ? 1.0f : 0.0f;
    env->logs[0].episode_length += 1.0f;
    compute_rewards(env, 0);
}

static int test_near_misses_merge_flicker_and_exclude_collisions(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];
    float rewards[2] = {0};
    Log logs[2];
    memset(logs, 0, sizeof(logs));
    const float near_x = 8.0f;
    const float far_x = 40.0f;
    init_risk_env(&env, agents, active, costs, near_x);
    env.logs = logs;
    env.rewards = rewards;
    env.dt = 0.1f;
    env.compute_eval_metrics = 1;
    agents[0].near_miss_last_step = -1;

    // a one-step gap continues the first near miss
    step_near_miss(&env, agents, near_x, false);
    step_near_miss(&env, agents, far_x, false);
    step_near_miss(&env, agents, near_x, false);
    EXPECT_NEAR(logs[0].near_miss_count, 1.0f, 1e-6f);
    EXPECT_NEAR(logs[0].near_miss_step_count, 2.0f, 1e-6f);

    for (int step = 0; step < 15; step++) {
        step_near_miss(&env, agents, far_x, false);
    }
    EXPECT_NEAR(logs[0].near_miss_step_count, 2.0f, 1e-6f);
    step_near_miss(&env, agents, near_x, false);
    EXPECT_NEAR(logs[0].near_miss_count, 2.0f, 1e-6f);

    step_near_miss(&env, agents, near_x, true);
    EXPECT_NEAR(logs[0].near_miss_count, 2.0f, 1e-6f);
    EXPECT_NEAR(logs[0].near_miss_step_count, 3.0f, 1e-6f);
    return 0;
}

static int test_risk_costs_components(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    // closing at 10 m/s over a 4 m bumper gap: TTC 0.4 s
    init_risk_env(&env, agents, active, costs, 8.0f);
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 0.0f, 1e-6f);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 1.0f, 1e-6f);

    init_risk_env(&env, agents, active, costs, 8.0f);
    agents[0].metrics_array[COLLISION_IDX] = 1.0f;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 1.0f, 1e-6f);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.0f, 1e-6f);

    init_risk_env(&env, agents, active, costs, 8.0f);
    agents[0].metrics_array[OFFROAD_IDX] = 1.0f;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 1.0f, 1e-6f);

    // a 36 m gap at 10 m/s: TTC 3.6 s, above the threshold
    init_risk_env(&env, agents, active, costs, 40.0f);
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 0.0f, 1e-6f);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.0f, 1e-6f);
    return 0;
}

static int test_risk_graded_transient_cost(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    // TTC 0.4 s: exp(1/TTC) saturates at the cap
    init_risk_env(&env, agents, active, costs, 8.0f);
    env.risk_transient_mode = RISK_TRANSIENT_GRADED;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 1.0f, 1e-6f);

    // TTC 2.25 s: halfway down the warning ramp, a tenth of the cap
    init_risk_env(&env, agents, active, costs, 26.5f);
    env.risk_transient_mode = RISK_TRANSIENT_GRADED;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.05f, 1e-5f);

    // TTC 3.6 s: past the warning horizon
    init_risk_env(&env, agents, active, costs, 40.0f);
    env.risk_transient_mode = RISK_TRANSIENT_GRADED;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.0f, 1e-6f);

    // stationary ego 2 m behind the lead: proximity alone, (1 - 2/4)^4
    init_risk_env(&env, agents, active, costs, 6.0f);
    env.risk_transient_mode = RISK_TRANSIENT_GRADED;
    agents[0].sim_vx = 0.0f;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.0625f, 1e-5f);

    init_risk_env(&env, agents, active, costs, 8.0f);
    env.risk_transient_mode = RISK_TRANSIENT_GRADED;
    agents[0].metrics_array[COLLISION_IDX] = 1.0f;
    compute_risk_costs(&env, 0);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 1.0f, 1e-6f);
    EXPECT_NEAR(costs[RISK_TRANSIENT_IDX], 0.0f, 1e-6f);
    return 0;
}

static void set_agent_speed(Agent *agent, float speed_mps) {
    agent->sim_vx = speed_mps * agent->cos_heading;
    agent->sim_vy = speed_mps * agent->sin_heading;
    update_agent_speed(agent);
}

static float transient_cost_in_mode(Drive *env, int mode) {
    env->risk_transient_mode = mode;
    compute_risk_costs(env, 0);
    return env->costs[RISK_TRANSIENT_IDX];
}

static int test_risk_contact_cost_needs_a_contact_path(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    // 4 m bumper gap closing at 10 m/s: contact in 0.4 s saturates like graded
    init_risk_env(&env, agents, active, costs, 8.0f);
    set_agent_speed(&agents[0], 10.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 1.0f, 1e-6f);

    // contact in 2.25 s: halfway down the warning ramp
    init_risk_env(&env, agents, active, costs, 26.5f);
    set_agent_speed(&agents[0], 10.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.05f, 1e-5f);

    // passes a parked car with 1.5 m to spare
    init_risk_env(&env, agents, active, costs, 8.0f);
    set_agent_speed(&agents[0], 10.0f);
    agents[1].sim_y = 3.5f;
    EXPECT_TRUE(transient_cost_in_mode(&env, RISK_TRANSIENT_GRADED) > 0.5f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);

    // queued 2 m behind a standing car
    init_risk_env(&env, agents, active, costs, 6.0f);
    set_agent_speed(&agents[0], 0.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);

    // further up the same slope
    init_risk_env(&env, agents, active, costs, 26.5f);
    set_agent_speed(&agents[0], 10.0f);
    agents[1].sim_z = 2.5f;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.05f, 1e-5f);

    // same path, but on a bridge overhead
    init_risk_env(&env, agents, active, costs, 8.0f);
    set_agent_speed(&agents[0], 10.0f);
    agents[1].sim_z = 6.0f;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);

    init_risk_env(&env, agents, active, costs, 8.0f);
    set_agent_speed(&agents[0], 10.0f);
    agents[0].metrics_array[COLLISION_IDX] = 1.0f;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);
    EXPECT_NEAR(costs[RISK_LATENT_IDX], 1.0f, 1e-6f);
    return 0;
}

static int test_risk_contact_cost_weighs_close_passes(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];
    const float lateral_gaps_m[4] = {-0.1f, 0.2f, 0.45f, 0.7f};
    const float expected_costs[4] = {1.0f, 0.5f, 0.2f, 0.0f};

    for (int k = 0; k < 4; k++) {
        init_risk_env(&env, agents, active, costs, 7.0f);
        set_agent_speed(&agents[0], 10.0f);
        agents[1].sim_y = 2.0f + lateral_gaps_m[k];
        EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), expected_costs[k], 1e-5f);
    }
    return 0;
}

static int test_risk_contact_cost_sees_head_on_and_rear_traffic(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    // 16 m gap closing at 20 m/s: contact in 0.8 s
    init_risk_env(&env, agents, active, costs, 20.0f);
    agents[1] = drive_test_agent(20.0f, 0.0f, (float) M_PI);
    set_agent_speed(&agents[0], 10.0f);
    set_agent_speed(&agents[1], 10.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_GRADED), 0.0f, 1e-6f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), expf(1.0f / 0.8f) / RISK_GRADED_MAX, 1e-4f);

    init_risk_env(&env, agents, active, costs, -12.0f);
    set_agent_speed(&agents[0], 0.0f);
    set_agent_speed(&agents[1], 10.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_GRADED), 0.0f, 1e-6f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), expf(1.0f / 0.8f) / RISK_GRADED_MAX, 1e-4f);
    return 0;
}

static int test_risk_contact_cost_follows_turns(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    // a left arc of 20 m radius at 8 m/s first touches the parked car at the 1.2 s sample
    init_risk_env(&env, agents, active, costs, 12.0f);
    agents[1].sim_y = 5.0f;
    set_agent_speed(&agents[0], 8.0f);
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);
    agents[0].accel_lat = 8.0f * 8.0f / 20.0f;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), expf(1.0f / 1.2f) / RISK_GRADED_MAX, 1e-4f);
    agents[0].accel_lat = -agents[0].accel_lat;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);
    return 0;
}

static int test_risk_contact_cost_warns_of_pedestrians_beside_the_path(void) {
    Drive env;
    Agent agents[2];
    int active[2];
    float costs[2 * RISK_COMPONENT_COUNT];

    init_risk_env(&env, agents, active, costs, 8.0f);
    set_agent_speed(&agents[0], 10.0f);
    agents[1].type = PEDESTRIAN;
    agents[1].sim_length = 1.0f;
    agents[1].sim_width = 1.0f;
    agents[1].sim_y = 3.0f;
    update_agent_radius(&agents[1]);
    env.risk_proximity_distance_m = 0.1f;
    float graded_cost = transient_cost_in_mode(&env, RISK_TRANSIENT_GRADED);
    EXPECT_TRUE(graded_cost > 0.1f);
    float contact_cost = transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT);
    EXPECT_NEAR(contact_cost, RISK_PEDESTRIAN_APPROACH_WEIGHT * graded_cost, 1e-5f);

    agents[1].type = VEHICLE;
    EXPECT_NEAR(transient_cost_in_mode(&env, RISK_TRANSIENT_CONTACT), 0.0f, 1e-6f);
    return 0;
}

static int test_reward_terminal_components(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};

    init_reward_env(&env, &agent, &log, active, reward);
    agent.sim_speed = 10.0f;
    agent.metrics_array[COLLISION_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], -4.0f, 1e-5f);
    EXPECT_NEAR(log.reward_collision, -4.0f, 1e-5f);

    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[OFFROAD_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], -4.0f, 1e-5f);
    EXPECT_NEAR(log.reward_offroad, -4.0f, 1e-5f);

    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[RED_LIGHT_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], -5.0f, 1e-5f);
    EXPECT_NEAR(log.reward_red_light, -5.0f, 1e-5f);

    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[STOP_SIGN_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], -5.0f, 1e-5f);
    EXPECT_NEAR(log.reward_stop_sign, -5.0f, 1e-5f);
    EXPECT_NEAR(log.stop_sign_violation_rate, 1.0f, 1e-5f);

    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(env.rewards[0], 2.0f, 1e-5f);
    EXPECT_NEAR(log.reward_goal, 2.0f, 1e-5f);
    return 0;
}

static int test_reward_goal_speed_gating(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};

    // GIGAFLOW: final waypoint reached above goal-speed → goal reward gated to 0
    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    agent.current_goal_idx = agent.goal_count;
    agent.reward_coefs[REWARD_COEF_GOAL_SPEED] = 3.0f;
    agent.sim_speed = 10.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(log.reward_goal, 0.0f, 1e-5f);

    // Same final waypoint but below goal-speed → full goal reward
    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[REACHED_GOAL_IDX] = 1.0f;
    agent.current_goal_idx = agent.goal_count;
    agent.reward_coefs[REWARD_COEF_GOAL_SPEED] = 3.0f;
    agent.sim_speed = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_NEAR(log.reward_goal, 2.0f, 1e-5f);
    return 0;
}

static int test_reward_coef_goal_speed_pinned(void) {
    Drive env = {0};
    Agent agent = {0};
    env.reward_randomization = 1;
    env.goal_speed = 3.0f;
    rng_seed(&env.rng_state, 7);

    for (int sample_idx = 0; sample_idx < 16; sample_idx++) {
        generate_reward_coefs(&env, &agent);
        EXPECT_NEAR(agent.reward_coefs[REWARD_COEF_GOAL_SPEED], 3.0f, 1e-6f);
    }
    return 0;
}

static int test_partner_obs_relative_velocity(void) {
    // Ego heading +x at 10 m/s; partner 20 m ahead heading +y at 5 m/s -> ego-frame relative velocity (-10, 5).
    Drive env = {0};
    env.obs_norm_speed_mps = 10.0f;
    env.obs_norm_xy_offset_m = 100.0f;
    env.obs_norm_z_m = 10.0f;
    env.obs_norm_veh_length_m = 10.0f;
    env.obs_norm_veh_width_m = 5.0f;
    env.obs_range_partner_m = 100.0f;
    env.obs_slots_partners_n = 2;
    env.num_agents = 2;
    env.active_agent_count = 2;
    int active[2] = {0, 1};
    env.active_agent_indices = active;
    Agent agents[2];
    agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    agents[0].sim_vx = 10.0f;
    agents[1] = drive_test_agent(20.0f, 0.0f, (float) M_PI / 2.0f);
    agents[1].sim_vy = 5.0f;
    update_agent_speed(&agents[0]);
    update_agent_speed(&agents[1]);
    env.agents = agents;
    PartnerScanEntry partner_scan[2] = {
        {agents[0].sim_x, agents[0].sim_y, agents[0].sim_z, 0},
        {agents[1].sim_x, agents[1].sim_y, agents[1].sim_z, 1},
    };
    float obs[2 * (PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES)];
    int partner_count = 0;

    memset(obs, 0, sizeof(obs));
    int end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 1);
    EXPECT_EQ_INT(end_idx, 2 * (PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES));
    EXPECT_NEAR(obs[7], 0.5f, 1e-5f);
    EXPECT_NEAR(obs[PARTNER_FEATURES], -1.0f, 1e-5f);
    EXPECT_NEAR(obs[PARTNER_FEATURES + 1], 0.5f, 1e-5f);
    return 0;
}

static int test_partner_obs_split_long_partner(void) {
    // Ego heading +x; 4 m car 10 m behind; 13 m truck 20 m ahead heading +y -> split at 7 m into 6.5 m pieces at y
    // -/+3.25.
    Drive env = {0};
    env.obs_norm_speed_mps = 10.0f;
    env.obs_norm_xy_offset_m = 100.0f;
    env.obs_norm_z_m = 10.0f;
    env.obs_norm_veh_length_m = 10.0f;
    env.obs_norm_veh_width_m = 5.0f;
    env.obs_range_partner_m = 100.0f;
    env.num_agents = 3;
    env.active_agent_count = 3;
    int active[3] = {0, 1, 2};
    env.active_agent_indices = active;
    Agent agents[3];
    agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    agents[1] = drive_test_agent(20.0f, 0.0f, (float) M_PI / 2.0f);
    agents[1].sim_length = 13.0f;
    agents[1].sim_vy = 5.0f;
    agents[2] = drive_test_agent(-10.0f, 0.0f, 0.0f);
    for (int agent_idx = 0; agent_idx < 3; agent_idx++) {
        update_agent_speed(&agents[agent_idx]);
    }
    env.agents = agents;
    PartnerScanEntry partner_scan[3] = {
        {agents[0].sim_x, agents[0].sim_y, agents[0].sim_z, 0},
        {agents[1].sim_x, agents[1].sim_y, agents[1].sim_z, 1},
        {agents[2].sim_x, agents[2].sim_y, agents[2].sim_z, 2},
    };
    const int row_features = PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES;
    float obs[3 * (PARTNER_FEATURES + PARTNER_RELATIVE_VELOCITY_FEATURES)];
    int partner_count = 0;

    env.obs_slots_partners_n = 3;
    env.obs_partner_split_length_m = 0.0f;
    memset(obs, 0, sizeof(obs));
    int end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 2);
    EXPECT_EQ_INT(end_idx, 3 * row_features);
    EXPECT_NEAR(obs[0], -0.1f, 1e-6f);
    EXPECT_NEAR(obs[row_features], 0.2f, 1e-6f);
    EXPECT_NEAR(obs[row_features + 1], 0.0f, 1e-6f);
    EXPECT_NEAR(obs[row_features + 3], 1.3f, 1e-6f);

    env.obs_partner_split_length_m = 7.0f;
    memset(obs, 0, sizeof(obs));
    end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 3);
    EXPECT_EQ_INT(end_idx, 3 * row_features);
    EXPECT_NEAR(obs[0], -0.1f, 1e-6f);
    EXPECT_NEAR(obs[3], 0.4f, 1e-6f);
    EXPECT_NEAR(obs[row_features], 0.2f, 1e-6f);
    EXPECT_NEAR(obs[row_features + 1], -0.0325f, 1e-6f);
    EXPECT_NEAR(obs[row_features + 3], 0.65f, 1e-6f);
    EXPECT_NEAR(obs[2 * row_features], 0.2f, 1e-6f);
    EXPECT_NEAR(obs[2 * row_features + 1], 0.0325f, 1e-6f);
    EXPECT_EQ_INT(memcmp(&obs[row_features + 2], &obs[2 * row_features + 2], (row_features - 2) * sizeof(float)), 0);

    env.obs_slots_partners_n = 2;
    memset(obs, 0, sizeof(obs));
    end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 2);
    EXPECT_EQ_INT(end_idx, 2 * row_features);
    EXPECT_NEAR(obs[0], -0.1f, 1e-6f);
    EXPECT_NEAR(obs[row_features + 1], -0.0325f, 1e-6f);
    return 0;
}

static int test_partner_obs_blind_step_hides_every_partner(void) {
    // Ego heading +x, blind for the frame; car 20 m ahead, car 20 m to the left
    Drive env = {0};
    env.obs_norm_speed_mps = 10.0f;
    env.obs_norm_xy_offset_m = 100.0f;
    env.obs_norm_z_m = 10.0f;
    env.obs_norm_veh_length_m = 10.0f;
    env.obs_norm_veh_width_m = 5.0f;
    env.obs_range_partner_m = 100.0f;
    env.obs_slots_partners_n = 3;
    env.num_agents = 3;
    env.active_agent_count = 3;
    int active[3] = {0, 1, 2};
    env.active_agent_indices = active;
    Agent agents[3];
    agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    agents[1] = drive_test_agent(20.0f, 0.0f, 0.0f);
    agents[2] = drive_test_agent(0.0f, 20.0f, 0.0f);
    for (int agent_idx = 0; agent_idx < 3; agent_idx++) {
        update_agent_speed(&agents[agent_idx]);
    }
    env.agents = agents;
    PartnerScanEntry partner_scan[3] = {
        {agents[0].sim_x, agents[0].sim_y, agents[0].sim_z, 0},
        {agents[1].sim_x, agents[1].sim_y, agents[1].sim_z, 1},
        {agents[2].sim_x, agents[2].sim_y, agents[2].sim_z, 2},
    };
    float obs[3 * PARTNER_ROW_FEATURES];
    int partner_count = 0;

    agents[0].partner_blindness_counter = 2;
    memset(obs, 0, sizeof(obs));
    int end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 0);
    EXPECT_EQ_INT(end_idx, 3 * PARTNER_ROW_FEATURES);
    EXPECT_EQ_INT(agents[0].partner_blindness_counter, 1);
    for (int i = 0; i < 3 * PARTNER_ROW_FEATURES; i++) {
        EXPECT_NEAR(obs[i], 0.0f, 0.0f);
    }

    agents[0].partner_blindness_counter = 0;
    memset(obs, 0, sizeof(obs));
    end_idx = write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 2);
    EXPECT_EQ_INT(end_idx, 3 * PARTNER_ROW_FEATURES);
    return 0;
}

static int test_partner_blindness_episode_rate_floor(void) {
    Drive env = {0};
    env.init_seed = 7;
    env.partner_blindness_prob_min = 0.2f;
    env.partner_blindness_prob = 0.4f;
    for (int episode = 0; episode < 16; episode++) {
        begin_episode_rng(&env);
        EXPECT_TRUE(env.episode_partner_blindness_prob >= 0.2f);
        EXPECT_TRUE(env.episode_partner_blindness_prob <= 0.4f);
    }
    env.partner_blindness_prob_min = 0.4f;
    begin_episode_rng(&env);
    EXPECT_NEAR(env.episode_partner_blindness_prob, 0.4f, 1e-6f);
    return 0;
}

static int test_partner_blindness_trigger_prob_one_blinds_every_frame(void) {
    // Trigger prob 1: the blind ego sees no partner in any frame, the first included
    Drive env = {0};
    rng_seed(&env.rng_state, 7);
    env.obs_norm_speed_mps = 10.0f;
    env.obs_norm_xy_offset_m = 100.0f;
    env.obs_norm_z_m = 10.0f;
    env.obs_norm_veh_length_m = 10.0f;
    env.obs_norm_veh_width_m = 5.0f;
    env.obs_range_partner_m = 100.0f;
    env.obs_slots_partners_n = 3;
    env.num_agents = 3;
    env.active_agent_count = 3;
    env.partner_blindness_duration = 1;
    env.partner_blindness_trigger_prob = 1.0f;
    int active[3] = {0, 1, 2};
    env.active_agent_indices = active;
    Agent agents[3];
    agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    agents[1] = drive_test_agent(20.0f, 0.0f, 0.0f);
    agents[2] = drive_test_agent(0.0f, 20.0f, 0.0f);
    for (int agent_idx = 0; agent_idx < 3; agent_idx++) {
        update_agent_speed(&agents[agent_idx]);
    }
    env.agents = agents;
    agents[0].is_blind_partner = 1;
    PartnerScanEntry partner_scan[3] = {
        {agents[0].sim_x, agents[0].sim_y, agents[0].sim_z, 0},
        {agents[1].sim_x, agents[1].sim_y, agents[1].sim_z, 1},
        {agents[2].sim_x, agents[2].sim_y, agents[2].sim_z, 2},
    };
    float obs[3 * PARTNER_ROW_FEATURES];
    int partner_count = 0;
    for (int frame = 0; frame < 20; frame++) {
        memset(obs, 0, sizeof(obs));
        write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
        EXPECT_EQ_INT(partner_count, 0);
    }

    env.partner_blindness_trigger_prob = 0.0f;
    agents[0].partner_blindness_counter = 0;
    memset(obs, 0, sizeof(obs));
    write_partner_obs(&env, &agents[0], 0, partner_scan, obs, 0, &partner_count);
    EXPECT_EQ_INT(partner_count, 2);
    return 0;
}

static int test_reward_lane_align_wrong_way(void) {
    Drive env;
    Agent agent;
    Log log;
    int active[1];
    float reward[1] = {0};

    init_reward_env(&env, &agent, &log, active, reward);
    reward[0] = 0.0f;
    agent.metrics_array[LANE_ANGLE_IDX] = -1.0f; // cos(θ_f) = -1 → driving against lane
    agent.sim_speed_signed = 5.0f;
    agent.reward_coefs[REWARD_COEF_LANE_ALIGN] = 1.0f;
    agent.reward_coefs[REWARD_COEF_VEL_ALIGN] = 1.0f;
    compute_rewards(&env, 0);
    EXPECT_TRUE(log.reward_lane_align < 0.0f);
    return 0;
}

static int test_lane_goal_distance_obs_unreachable_reads_far(void) {
    const float norm_m = LANE_GRAPH_DISTANCE_NORM_M;
    float dest[2];

    write_lane_goal_distance_obs(0.25f * norm_m, 0.5f * norm_m, dest);
    EXPECT_NEAR(dest[0], 0.25f, 1e-6f);
    EXPECT_NEAR(dest[1], -0.25f, 1e-6f);

    // Unreachable lane next to an ego lane 3 norms from the goal: must read worse than ego, not closer.
    write_lane_goal_distance_obs(INFINITY, 3.0f * norm_m, dest);
    EXPECT_NEAR(dest[0], 1.0f, 1e-6f);
    EXPECT_NEAR(dest[1], 1.0f, 1e-6f);

    write_lane_goal_distance_obs(3.0f * norm_m, INFINITY, dest);
    EXPECT_NEAR(dest[0], 1.0f, 1e-6f);
    EXPECT_NEAR(dest[1], -1.0f, 1e-6f);

    write_lane_goal_distance_obs(INFINITY, INFINITY, dest);
    EXPECT_NEAR(dest[0], 1.0f, 1e-6f);
    EXPECT_NEAR(dest[1], 0.0f, 1e-6f);

    write_lane_goal_distance_obs(0.25f * norm_m, -1.0f, dest);
    EXPECT_NEAR(dest[0], 0.25f, 1e-6f);
    EXPECT_NEAR(dest[1], 0.0f, 1e-6f);

    write_lane_goal_distance_obs(-1.0f, 0.5f * norm_m, dest);
    EXPECT_NEAR(dest[0], 0.0f, 1e-6f);
    EXPECT_NEAR(dest[1], 0.0f, 1e-6f);
    return 0;
}

static int test_lane_graph_distance_to_goal_sentinels(void) {
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    EXPECT_TRUE(env.lane_graph.n_lanes >= 2);
    int lane_idx = env.lane_graph.lane_ids[0];
    int goal_graph_idx = 1;
    float *stored_distance_m = &env.lane_graph.distances[goal_graph_idx * env.lane_graph.n_lanes + 0];

    *stored_distance_m = 123.0f;
    EXPECT_NEAR(lane_graph_distance_to_goal_m(&env, lane_idx, goal_graph_idx), 123.0f, 1e-6f);
    *stored_distance_m = INFINITY;
    EXPECT_TRUE(isinf(lane_graph_distance_to_goal_m(&env, lane_idx, goal_graph_idx)));
    *stored_distance_m = -1.0f;
    EXPECT_TRUE(isinf(lane_graph_distance_to_goal_m(&env, lane_idx, goal_graph_idx)));
    EXPECT_TRUE(lane_graph_distance_to_goal_m(&env, -1, goal_graph_idx) < 0.0f);
    EXPECT_TRUE(lane_graph_distance_to_goal_m(&env, env.num_road_elements, goal_graph_idx) < 0.0f);

    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_lane_goal_distance_obs_unreachable_reads_far);
    RUN_TEST(test_lane_graph_distance_to_goal_sentinels);
    RUN_TEST(test_observation_size_formula);
    RUN_TEST(test_lane_speed_limit_column);
    RUN_TEST(test_observation_zero_fill_and_valid_counts);
    RUN_TEST(test_reward_terminal_components);
    RUN_TEST(test_reward_excludes_hazard_terms);
    RUN_TEST(test_near_misses_merge_flicker_and_exclude_collisions);
    RUN_TEST(test_risk_costs_components);
    RUN_TEST(test_risk_graded_transient_cost);
    RUN_TEST(test_risk_contact_cost_needs_a_contact_path);
    RUN_TEST(test_risk_contact_cost_weighs_close_passes);
    RUN_TEST(test_risk_contact_cost_sees_head_on_and_rear_traffic);
    RUN_TEST(test_risk_contact_cost_follows_turns);
    RUN_TEST(test_risk_contact_cost_warns_of_pedestrians_beside_the_path);
    RUN_TEST(test_hazard_penalty_scale_multiplies_both_hazard_terms);
    RUN_TEST(test_near_miss_penalty_charges_the_transient_risk_per_second);
    RUN_TEST(test_reward_goal_speed_gating);
    RUN_TEST(test_reward_coef_goal_speed_pinned);
    RUN_TEST(test_partner_obs_relative_velocity);
    RUN_TEST(test_partner_obs_split_long_partner);
    RUN_TEST(test_partner_obs_blind_step_hides_every_partner);
    RUN_TEST(test_partner_blindness_episode_rate_floor);
    RUN_TEST(test_partner_blindness_trigger_prob_one_blinds_every_frame);
    RUN_TEST(test_reward_lane_align_wrong_way);
    return test_summary(failures);
}
