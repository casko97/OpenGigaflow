#ifndef OPENGIGAFLOW_ARTICULATED_H
#define OPENGIGAFLOW_ARTICULATED_H

// trailer axle never slips sideways; the hitch is a fixed point on the tractor

// to-heading minus from-heading, wrapped to (-pi, pi]
static float heading_difference_rad(float from_cos, float from_sin, float to_cos, float to_sin) {
    return atan2f(to_sin * from_cos - to_cos * from_sin, to_cos * from_cos + to_sin * from_sin);
}

static void invalidate_rig_trailer(Drive *env, const Agent *tractor) {
    if (tractor->rig_role != RIG_ROLE_TRACTOR) {
        return;
    }
    invalidate_agent(&env->agents[tractor->rig_partner_idx]);
}

static void compute_hitch_point(
    const Agent *tractor,
    float cos_heading,
    float sin_heading,
    float x,
    float y,
    float *out) {
    out[0] = x - tractor->hitch_offset_m * cos_heading;
    out[1] = y - tractor->hitch_offset_m * sin_heading;
}

static void set_trailer_pose_from_hitch(Agent *trailer, const float *hitch, float trailer_heading) {
    trailer->sim_heading = normalize_heading(trailer_heading);
    trailer->cos_heading = cosf(trailer->sim_heading);
    trailer->sin_heading = sinf(trailer->sim_heading);
    trailer->sim_x = hitch[0] - trailer->hitch_to_center_m * trailer->cos_heading;
    trailer->sim_y = hitch[1] - trailer->hitch_to_center_m * trailer->sin_heading;
}

static void place_trailer_aligned(const Agent *tractor, Agent *trailer) {
    float hitch[2];
    compute_hitch_point(tractor, tractor->cos_heading, tractor->sin_heading, tractor->sim_x, tractor->sim_y, hitch);
    set_trailer_pose_from_hitch(trailer, hitch, tractor->sim_heading);
    trailer->sim_z = tractor->sim_z;
}

static int trailer_substep_count(float dt, float hitch_travel_m) {
    int count_by_time = (int) ceilf(dt / TRAILER_SUBSTEP_MAX_SECONDS);
    int count_by_distance = (int) ceilf(hitch_travel_m / TRAILER_SUBSTEP_MAX_DISTANCE_M);
    int count = count_by_time > count_by_distance ? count_by_time : count_by_distance;
    return count > TRAILER_MAX_SUBSTEPS ? TRAILER_MAX_SUBSTEPS : count;
}

// Follows the tractor's motion from its prev pose to its current pose; mutates only the trailer.
static void move_trailer(Drive *env, int tractor_idx) {
    Agent *tractor = &env->agents[tractor_idx];
    Agent *trailer = &env->agents[tractor->rig_partner_idx];
    copy_pose_to_prev(trailer);
    trailer->articulation_clamped = 0;
    if (tractor->sim_valid != 1) {
        invalidate_agent(trailer);
        return;
    }

    float hitch_start[2], hitch_end[2];
    compute_hitch_point(
        tractor,
        tractor->prev_cos_heading,
        tractor->prev_sin_heading,
        tractor->prev_x,
        tractor->prev_y,
        hitch_start);
    compute_hitch_point(tractor, tractor->cos_heading, tractor->sin_heading, tractor->sim_x, tractor->sim_y, hitch_end);
    float tractor_heading_start = atan2f(tractor->prev_sin_heading, tractor->prev_cos_heading);
    float tractor_heading_delta = normalize_heading(tractor->sim_heading - tractor_heading_start);

    float axle_x = trailer->sim_x - (trailer->hitch_to_axle_m - trailer->hitch_to_center_m) * trailer->cos_heading;
    float axle_y = trailer->sim_y - (trailer->hitch_to_axle_m - trailer->hitch_to_center_m) * trailer->sin_heading;
    float trailer_heading = trailer->sim_heading;
    float hitch_travel_m = compute_euclidean_distance(hitch_start[0], hitch_start[1], hitch_end[0], hitch_end[1]);
    int substep_count = trailer_substep_count(env->dt, hitch_travel_m);
    float hitch[2] = {hitch_start[0], hitch_start[1]};
    for (int substep = 1; substep <= substep_count; substep++) {
        float fraction = (float) substep / (float) substep_count;
        hitch[0] = hitch_start[0] + fraction * (hitch_end[0] - hitch_start[0]);
        hitch[1] = hitch_start[1] + fraction * (hitch_end[1] - hitch_start[1]);
        // projecting the axle onto the moved hitch is the first-order no-slip update, forwards and in reverse
        trailer_heading = atan2f(hitch[1] - axle_y, hitch[0] - axle_x);
        float tractor_heading = tractor_heading_start + fraction * tractor_heading_delta;
        float articulation_rad = normalize_heading(trailer_heading - tractor_heading);
        if (fabsf(articulation_rad) > env->max_articulation_angle_rad) {
            trailer_heading = tractor_heading + copysignf(env->max_articulation_angle_rad, articulation_rad);
            trailer->articulation_clamped = 1;
        }
        axle_x = hitch[0] - trailer->hitch_to_axle_m * cosf(trailer_heading);
        axle_y = hitch[1] - trailer->hitch_to_axle_m * sinf(trailer_heading);
    }

    set_trailer_pose_from_hitch(trailer, hitch_end, trailer_heading);
    trailer->sim_z = tractor->sim_z;
    trailer->sim_vx = (trailer->sim_x - trailer->prev_x) / env->dt;
    trailer->sim_vy = (trailer->sim_y - trailer->prev_y) / env->dt;
    update_agent_speed(trailer);
}

#endif
