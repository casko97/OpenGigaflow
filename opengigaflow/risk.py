"""Risk-aware PPO-Lagrangian: the risk critic's rollout state, cost returns, critic fit and Lagrange multiplier."""

import math

import torch
import torch.nn.functional as F

from opengigaflow.advantage import compute_puff_advantage
from opengigaflow.ocean import torch as drive_torch
from opengigaflow.ocean.drive import binding

THRESHOLD_MODE_FIXED = "fixed"
THRESHOLD_MODE_EWMA = "ewma"
THRESHOLD_MODE_EWAF = "ewaf"
ADVANTAGE_STD_EPSILON = 1e-8
# measured risk is never negative, so the relative gap is at least -1; this bounds the rise to the same speed
MAX_RELATIVE_RISK_GAP = 1.0
RISK_STATE_VERSION = 3
EMBEDDING_REFRESH_CHUNK_ROWS = 16384
RISK_COMPONENT_NAMES = {binding.RISK_LATENT_IDX: "latent", binding.RISK_TRANSIENT_IDX: "transient"}
RISK_CRITIC_POLICY_KEYS = (
    "ego_input_size",
    "partner_input_size",
    "lane_input_size",
    "boundary_input_size",
    "traffic_control_input_size",
    "context_input_size",
    "backbone_hidden_size",
    "backbone_num_layers",
    "critic_hidden_size",
    "critic_num_layers",
    "encoder_activation",
    "encoder_layer_norm",
    "backbone_activation",
    "backbone_layer_norm",
    "critic_head_layer_norm",
    "fused_slot_encoder",
)


def component_list(latent_value, transient_value):
    values = [0.0] * binding.RISK_COMPONENT_COUNT
    values[binding.RISK_LATENT_IDX] = latent_value
    values[binding.RISK_TRANSIENT_IDX] = transient_value
    return values


def build_risk_critic(risk_config, policy_config, env, device):
    critic = drive_torch.RiskCritic(
        env,
        critic_type=risk_config["critic_type"],
        history_steps=risk_config["history_steps"],
        tcn_channels=list(risk_config["tcn_channels"]),
        tcn_kernel_size=risk_config["tcn_kernel_size"],
        component_horizon_seconds=component_list(
            risk_config["latent_horizon_seconds"], risk_config["transient_horizon_seconds"]
        ),
        component_weights=component_list(risk_config["latent_weight"], risk_config["transient_weight"]),
        **{key: policy_config[key] for key in RISK_CRITIC_POLICY_KEYS},
    )
    return critic.to(device)


def component_discounts(dt_seconds, component_horizon_seconds):
    return torch.exp(-dt_seconds / component_horizon_seconds).float()


def component_cost_scales(discounts):
    # a latent event ends the agent's decisions, so its discounted count already lies in [0, 1]
    cost_scales = torch.ones_like(discounts)
    cost_scales[binding.RISK_TRANSIENT_IDX] = 1.0 - discounts[binding.RISK_TRANSIENT_IDX]
    return cost_scales


def compute_risk_returns(component_values, scaled_costs, terminals, masks, discounts, gae_lambda):
    """Per-component GAE advantages and lambda-return targets [S, T, components]; masked rows get zeros."""
    effective_terminals = (terminals | ~masks).float()
    component_advantages = [
        compute_puff_advantage(
            component_values[:, :, component_idx].contiguous(),
            scaled_costs[:, :, component_idx].contiguous(),
            effective_terminals,
            float(discounts[component_idx]),
            gae_lambda,
        )
        for component_idx in range(component_values.shape[2])
    ]
    invalid_rows = ~masks.unsqueeze(2)
    advantages = torch.stack(component_advantages, dim=2).masked_fill(invalid_rows, 0.0)
    return advantages, (advantages + component_values).masked_fill(invalid_rows, 0.0)


def distributed_masked_mean(values, masks):
    totals = torch.stack([values.masked_fill(~masks, 0.0).sum().double(), masks.sum().double()])
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    return totals[0] / totals[1]


def distributed_rate_per_decision(values, masks):
    # an event's cost arrives on the row after the decision, which the stopped agent's mask already excludes
    totals = torch.stack([values.sum().double(), masks.sum().double()])
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    return totals[0] / totals[1]


def distributed_collision_rate(latent_costs, terminals, masks):
    """Share of the agent episodes ending in the rollout that end in a latent event; None when none ends."""
    # a stopped agent repeats its terminal every step, so only the one right after a decision is an episode end
    episode_ends = terminals[:, 1:] & masks[:, :-1]
    totals = torch.stack([(latent_costs[:, 1:] * episode_ends).sum().double(), episode_ends.sum().double()])
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    if totals[1].item() == 0:
        return None
    return (totals[0] / totals[1]).item()


def distributed_standardize(values, masks):
    mean = distributed_masked_mean(values, masks)
    std = distributed_masked_mean((values.double() - mean).square(), masks).sqrt()
    return ((values - mean.float()) / (std.float() + ADVANTAGE_STD_EPSILON)).masked_fill(~masks, 0.0)


def trim_to_global_minimum(indices, generator):
    """Equal counts on every rank, so ranks take the same number of averaged critic steps."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
        return indices
    global_count = torch.tensor([indices.numel()], device=indices.device)
    torch.distributed.all_reduce(global_count, op=torch.distributed.ReduceOp.MIN)
    keep = torch.randperm(indices.numel(), generator=generator)[: global_count.item()]
    return indices[keep.to(indices.device)]


class RiskHistory:
    """Each agent's last history_steps - 1 observations and critic embeddings, oldest first, reset at episode ends."""

    def __init__(self, agent_count, prior_steps, observation_shape, observation_dtype, embedding_size, device):
        self.prior_steps = prior_steps
        self.observations = torch.zeros(
            agent_count, prior_steps, *observation_shape, dtype=observation_dtype, device=device
        )
        self.embeddings = torch.zeros(agent_count, prior_steps, embedding_size, device=device)
        self.lengths = torch.zeros(agent_count, dtype=torch.long, device=device)

    def embedding_windows(self, agents, embeddings):
        return torch.cat([self.embeddings[agents], embeddings.float().unsqueeze(1)], dim=1)

    def push(self, agents, observations, embeddings, episode_ended):
        if self.prior_steps > 0:
            newest_observations = observations.to(self.observations.dtype).unsqueeze(1)
            self.observations[agents] = torch.cat([self.observations[agents, 1:], newest_observations], dim=1)
            self.embeddings[agents] = torch.cat([self.embeddings[agents, 1:], embeddings.float().unsqueeze(1)], dim=1)
        extended_lengths = torch.clamp(self.lengths[agents] + 1, max=self.prior_steps)
        self.lengths[agents] = extended_lengths.masked_fill(episode_ended, 0)

    def refresh_embeddings(self, embed, amp_context):
        """Re-embed the stored observations after a critic update, so rollout windows match the current weights."""
        if self.prior_steps == 0:
            return
        agent_count = self.observations.shape[0]
        flat_observations = self.observations.reshape(agent_count * self.prior_steps, -1)
        flat_embeddings = self.embeddings.view(agent_count * self.prior_steps, -1)
        with torch.no_grad(), amp_context:
            for start in range(0, flat_observations.shape[0], EMBEDDING_REFRESH_CHUNK_ROWS):
                end = start + EMBEDDING_REFRESH_CHUNK_ROWS
                flat_embeddings[start:end] = embed(flat_observations[start:end].float()).float()


class MultiplierController:
    """PID control (Stooke et al., 2020) of one lambda on the relative gap between measured risk and its limit."""

    def __init__(self, config):
        self.integral_gain = config["lambda_learning_rate"]
        self.proportional_gain = config["proportional_gain"]
        self.derivative_gain = config["derivative_gain"]
        self.gap_smoothing_alpha = config["gap_smoothing_alpha"]
        self.multiplier_min = config["lambda_min"]
        self.multiplier_max = math.inf if config["lambda_max"] is None else config["lambda_max"]
        self.integral = config["lambda_initial"]
        self.multiplier = config["lambda_initial"]
        self.smoothed_gap = None

    def step(self, measured, limit):
        relative_gap = min((measured - limit) / limit, MAX_RELATIVE_RISK_GAP)
        previous_gap = relative_gap if self.smoothed_gap is None else self.smoothed_gap
        self.smoothed_gap = previous_gap + self.gap_smoothing_alpha * (relative_gap - previous_gap)
        # P and D only add pressure, so below the limit lambda follows the integral alone
        gap_excess = max(self.smoothed_gap, 0.0)
        gap_rise = max(self.smoothed_gap - previous_gap, 0.0)
        self.integral = self._bounded(self.integral + self.integral_gain * relative_gap)
        self.multiplier = self._bounded(
            self.integral + self.proportional_gain * gap_excess + self.derivative_gain * gap_rise
        )

    def _bounded(self, value):
        return min(max(value, self.multiplier_min), self.multiplier_max)

    def state_dict(self):
        return {"multiplier": self.multiplier, "integral": self.integral, "smoothed_gap": self.smoothed_gap}

    def load_state_dict(self, state):
        self.multiplier = state["multiplier"]
        self.integral = state["integral"]
        self.smoothed_gap = state["smoothed_gap"]


def combine_advantages(task_advantages, risk_terms, masks):
    """(A_task - sum lambda * A_risk) / (1 + sum lambda), each standardized on its own, so each lambda is unitless."""
    combined = distributed_standardize(task_advantages, masks)
    total_weight = 1.0
    for multiplier, risk_advantages in risk_terms:
        combined = combined - multiplier * distributed_standardize(risk_advantages, masks)
        total_weight += multiplier
    return (combined / total_weight).masked_fill(~masks, 0.0)


class RiskLagrangian:
    """lambda >= 0, raised while the measured risk exceeds the fixed, EWMA or EWAF threshold and lowered below it."""

    def __init__(self, lagrangian_config):
        self.threshold_mode = lagrangian_config["threshold_mode"]
        self.cost_limit = lagrangian_config["cost_limit"]
        self.min_cost_limit = lagrangian_config["min_cost_limit"]
        self.ewma_alpha = lagrangian_config["ewma_alpha"]
        self.ewma_catchup_alpha = lagrangian_config["ewma_catchup_alpha"]
        self.ewma_catchup_band = lagrangian_config["ewma_catchup_band"]
        self.ewma_tightening = lagrangian_config["ewma_tightening"]
        self.ewaf_weight_floor = lagrangian_config["ewaf_weight_floor"]
        self.ewaf_decay_scale = lagrangian_config["ewaf_decay_scale"]
        self.risk_forecast = self.cost_limit
        self.ewaf_threshold = self.cost_limit
        self.ewaf_keep_weight = 0.5
        self.ewaf_adapt_weight = 0.5
        self.previous_measured_risk = None
        self.controller = MultiplierController(lagrangian_config)

    @property
    def multiplier(self):
        return self.controller.multiplier

    def threshold(self):
        if self.threshold_mode == THRESHOLD_MODE_FIXED:
            return self.cost_limit
        if self.threshold_mode == THRESHOLD_MODE_EWMA:
            return max(self.min_cost_limit, (1.0 - self.ewma_tightening) * self.risk_forecast)
        return self.ewaf_threshold

    def update(self, measured_risk, collision_rate):
        threshold = self.threshold()
        self.controller.step(measured_risk, threshold)
        stats = {
            "risk_lambda": self.multiplier,
            "risk_lambda_integral": self.controller.integral,
            "risk_threshold": threshold,
        }
        if self.threshold_mode == THRESHOLD_MODE_EWMA:
            self._update_ewma(measured_risk)
            stats["risk_forecast"] = self.risk_forecast
        if self.threshold_mode == THRESHOLD_MODE_EWAF:
            self._update_ewaf(measured_risk, collision_rate)
            stats["risk_ewaf_keep_weight"] = self.ewaf_keep_weight
            stats["risk_ewaf_adapt_weight"] = self.ewaf_adapt_weight
        return stats

    def _update_ewma(self, measured_risk):
        relative_gap = abs(measured_risk - self.risk_forecast) / max(self.risk_forecast, self.min_cost_limit)
        alpha = self.ewma_catchup_alpha if relative_gap > self.ewma_catchup_band else self.ewma_alpha
        self.risk_forecast += alpha * (measured_risk - self.risk_forecast)

    def _update_ewaf(self, measured_risk, collision_rate):
        """Dual-SAC's two-expert forecaster: a large lambda locks the threshold, collisions release it."""
        risk_change = 0.0 if self.previous_measured_risk is None else measured_risk - self.previous_measured_risk
        self.previous_measured_risk = measured_risk
        lambda_pressure = math.tanh(self.multiplier) / 2.0 + 0.5
        adapt_weight = self.ewaf_adapt_weight * math.exp(-self.ewaf_decay_scale * lambda_pressure)
        keep_weight = self.ewaf_keep_weight * math.exp(-self.ewaf_decay_scale * collision_rate)
        adapt_weight = max(adapt_weight, self.ewaf_weight_floor)
        keep_weight = max(keep_weight, self.ewaf_weight_floor)
        weight_total = adapt_weight + keep_weight
        self.ewaf_adapt_weight = adapt_weight / weight_total
        self.ewaf_keep_weight = keep_weight / weight_total
        self.ewaf_threshold = max(self.min_cost_limit, self.ewaf_threshold + self.ewaf_adapt_weight * risk_change)

    def state_dict(self):
        return {
            **self.controller.state_dict(),
            "risk_forecast": self.risk_forecast,
            "ewaf_threshold": self.ewaf_threshold,
            "ewaf_keep_weight": self.ewaf_keep_weight,
            "ewaf_adapt_weight": self.ewaf_adapt_weight,
            "previous_measured_risk": self.previous_measured_risk,
        }

    def load_state_dict(self, state):
        self.controller.load_state_dict(state)
        self.risk_forecast = state["risk_forecast"]
        self.ewaf_threshold = state["ewaf_threshold"]
        self.ewaf_keep_weight = state["ewaf_keep_weight"]
        self.ewaf_adapt_weight = state["ewaf_adapt_weight"]
        self.previous_measured_risk = state["previous_measured_risk"]


class CrashLagrangian:
    """lambda on the share of agent episodes ending in a crash; its limit only tightens, down to rate_limit."""

    def __init__(self, crash_config):
        self.rate_limit = crash_config["rate_limit"]
        self.tightening = crash_config["tightening"]
        self.forecast_alpha = crash_config["forecast_alpha"]
        self.controller = MultiplierController(crash_config)
        self.rate_forecast = None
        self.limit = self.rate_limit if self.tightening is None else 1.0

    @property
    def multiplier(self):
        return self.controller.multiplier

    def stats(self):
        return {
            "risk_crash_lambda": self.multiplier,
            "risk_crash_lambda_integral": self.controller.integral,
            "risk_crash_limit": self.limit,
        }

    def update(self, crash_rate):
        if self.tightening is not None:
            self._tighten_limit(crash_rate)
        self.controller.step(crash_rate, self.limit)

    def _tighten_limit(self, crash_rate):
        if self.rate_forecast is None:
            self.rate_forecast = crash_rate
        self.rate_forecast += self.forecast_alpha * (crash_rate - self.rate_forecast)
        self.limit = max(self.rate_limit, min(self.limit, (1.0 - self.tightening) * self.rate_forecast))

    def state_dict(self):
        return {**self.controller.state_dict(), "rate_forecast": self.rate_forecast, "limit": self.limit}

    def load_state_dict(self, state):
        self.controller.load_state_dict(state)
        self.rate_forecast = state["rate_forecast"]
        self.limit = state["limit"]


class RiskLearner:
    """Records costs and risk values during PPO rollouts, fits the risk critic on-policy and steps lambda."""

    def __init__(
        self,
        risk_config,
        train_config,
        critic,
        segments,
        horizon,
        agent_count,
        observation_shape,
        observation_dtype,
        minibatch_size,
        dt_seconds,
        amp_context,
    ):
        device = train_config["device"]
        component_count = binding.RISK_COMPONENT_COUNT
        self.critic = critic
        self.amp_context = amp_context
        self.horizon = horizon
        self.discounts = component_discounts(dt_seconds, critic.component_horizon_seconds).to(device)
        self.cost_scales = component_cost_scales(self.discounts)
        self.component_weights = critic.component_weights
        self.gae_lambda = risk_config["gae_lambda"]
        self.update_epochs = risk_config["update_epochs"]
        self.fit_fraction = risk_config["fit_fraction"]
        self.embed = critic.embed
        self.window_logits = critic.risk_logits
        self.sequence_logits = critic
        if train_config["compile"] and risk_config["compile"]:
            compile_kwargs = {"mode": train_config["compile_mode"], "fullgraph": train_config["compile_fullgraph"]}
            self.embed = torch.compile(critic.embed, **compile_kwargs)
            self.window_logits = torch.compile(critic.risk_logits, **compile_kwargs)
            self.sequence_logits = torch.compile(critic, **compile_kwargs)
        self.use_value_bootstrapping = train_config["use_value_bootstrapping"]
        self.max_grad_norm = train_config["max_grad_norm"]
        # as many windows per step as when each window ran the backbone history_steps times within a PPO minibatch
        self.minibatch_segments = max(1, minibatch_size // (critic.history_steps * horizon))
        prior_steps = critic.history_steps - 1
        self.history = RiskHistory(
            agent_count, prior_steps, observation_shape, observation_dtype, critic.embedding_size, device
        )
        self.costs = torch.zeros(segments, horizon, component_count, device=device)
        self.scaled_costs = torch.zeros(segments, horizon, component_count, device=device)
        self.component_values = torch.zeros(segments, horizon, component_count, device=device)
        self.history_lengths = torch.zeros(segments, horizon, dtype=torch.long, device=device)
        self.history_prefix = torch.zeros(
            segments, prior_steps, *observation_shape, dtype=observation_dtype, device=device
        )
        self.optimizer = torch.optim.AdamW(
            critic.parameters(),
            lr=risk_config["learning_rate"],
            betas=(train_config["adam_beta1"], train_config["adam_beta2"]),
            eps=train_config["adam_eps"],
        )
        # its own stream, so critic shuffles never shift the policy's sampling
        self.generator = torch.Generator().manual_seed(torch.initial_seed())
        self.lagrangian = None
        if risk_config["lagrangian"]["enabled"]:
            self.lagrangian = RiskLagrangian(risk_config["lagrangian"])
        self.crash_lagrangian = None
        if risk_config["lagrangian"]["enabled"] and risk_config["lagrangian"]["crash"]["enabled"]:
            self.crash_lagrangian = CrashLagrangian(risk_config["lagrangian"]["crash"])
        if torch.distributed.is_initialized():
            for parameter in critic.parameters():
                torch.distributed.broadcast(parameter.data, src=0)

    def begin_rollout(self):
        self.history.refresh_embeddings(self.embed, self.amp_context)

    def record_step(self, agents, batch_rows, step_idx, observations, action_logits, costs, truncated, episode_ended):
        with torch.no_grad():
            with self.amp_context:
                embeddings = self.embed(observations)
            history_lengths = self.history.lengths[agents]
            cost_logits = self.window_logits(self.history.embedding_windows(agents, embeddings), history_lengths)
            component_values = drive_torch.risk_component_values(cost_logits, action_logits)
            scaled_costs = costs * self.cost_scales
            if self.use_value_bootstrapping:
                # truncated agents expose the pre-reset state here, so V_c(o) is the cost bootstrap
                scaled_costs = scaled_costs + truncated.unsqueeze(1) * self.discounts * component_values
            if step_idx == 0:
                self.history_prefix[batch_rows] = self.history.observations[agents]
            self.costs[batch_rows, step_idx] = costs
            self.scaled_costs[batch_rows, step_idx] = scaled_costs
            self.component_values[batch_rows, step_idx] = component_values
            self.history_lengths[batch_rows, step_idx] = history_lengths
            self.history.push(agents, observations, embeddings, episode_ended)

    def update(self, observations, actions, terminals, masks, lagrangian_active=True):
        """Fit the critic and step an active Lagrangian; returns (its [(lambda, risk advantages)] or None, stats)."""
        advantages, returns = compute_risk_returns(
            self.component_values, self.scaled_costs, terminals, masks, self.discounts, self.gae_lambda
        )
        stats = self._fit_critic(observations, actions, returns, masks)
        for component_idx, component_name in RISK_COMPONENT_NAMES.items():
            component_rate = distributed_rate_per_decision(self.costs[:, :, component_idx], masks)
            stats[f"risk_{component_name}_cost_rate"] = component_rate.item()
        measured_risk = distributed_masked_mean((returns * self.component_weights).sum(dim=2), masks).item()
        stats["risk_estimate"] = measured_risk
        if self.lagrangian is None:
            return None, stats
        if not lagrangian_active:
            stats["risk_lambda"] = self.lagrangian.multiplier
            stats["risk_threshold"] = self.lagrangian.threshold()
            if self.crash_lagrangian is not None:
                stats.update(self.crash_lagrangian.stats())
            return None, stats
        collision_rate = distributed_collision_rate(self.costs[:, :, binding.RISK_LATENT_IDX], terminals, masks)
        if collision_rate is not None:
            stats["risk_collision_rate"] = collision_rate
        if self.crash_lagrangian is not None:
            return self._separate_risk_terms(advantages, returns, masks, collision_rate, stats), stats
        stats.update(self.lagrangian.update(measured_risk, collision_rate or 0.0))
        risk_advantages = (advantages * self.component_weights).sum(dim=2)
        stats["risk_advantage_abs_mean"] = distributed_masked_mean(risk_advantages.abs(), masks).item()
        return [(self.lagrangian.multiplier, risk_advantages)], stats

    def _separate_risk_terms(self, advantages, returns, masks, collision_rate, stats):
        near_miss_risk = distributed_masked_mean(returns[:, :, binding.RISK_TRANSIENT_IDX], masks).item()
        stats["risk_near_miss_estimate"] = near_miss_risk
        stats.update(self.lagrangian.update(near_miss_risk, collision_rate or 0.0))
        if collision_rate is not None:
            self.crash_lagrangian.update(collision_rate)
        stats.update(self.crash_lagrangian.stats())
        return [
            (self.lagrangian.multiplier, advantages[:, :, binding.RISK_TRANSIENT_IDX]),
            (self.crash_lagrangian.multiplier, advantages[:, :, binding.RISK_LATENT_IDX]),
        ]

    def _average_gradients_across_ranks(self):
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return
        world_size = torch.distributed.get_world_size()
        gradients = [parameter.grad for parameter in self.critic.parameters()]
        flat_gradients = torch._utils._flatten_dense_tensors(gradients)
        torch.distributed.all_reduce(flat_gradients, op=torch.distributed.ReduceOp.SUM)
        flat_gradients /= world_size
        for gradient, averaged in zip(gradients, torch._utils._unflatten_dense_tensors(flat_gradients, gradients)):
            gradient.copy_(averaged)

    def _fit_critic(self, observations, actions, returns, masks):
        component_count = returns.shape[2]
        valid_segments = trim_to_global_minimum(
            torch.nonzero(masks.any(dim=1), as_tuple=False).flatten(), self.generator
        )
        if self.fit_fraction < 1.0:
            # every rank holds the same count after the trim, so every rank keeps the same count
            fit_count = math.ceil(self.fit_fraction * valid_segments.numel())
            kept = torch.randperm(valid_segments.numel(), generator=self.generator)[:fit_count]
            valid_segments = valid_segments[kept.to(valid_segments.device)]
        segment_count = valid_segments.numel()
        update_count = 0
        loss_sum = torch.zeros((), device=returns.device)
        residual_square_sum = torch.zeros(component_count, device=returns.device)
        for _ in range(self.update_epochs):
            permutation = torch.randperm(segment_count, generator=self.generator).to(valid_segments.device)
            shuffled_segments = valid_segments[permutation]
            for start in range(0, segment_count, self.minibatch_segments):
                minibatch_segments = shuffled_segments[start : start + self.minibatch_segments]
                observation_sequences = torch.cat(
                    [self.history_prefix[minibatch_segments], observations[minibatch_segments]], dim=1
                )
                with self.amp_context:
                    cost_logits = self.sequence_logits(
                        observation_sequences.float(), self.history_lengths[minibatch_segments]
                    )
                fit_logits = drive_torch.taken_cost_logits(cost_logits.float(), actions[minibatch_segments].reshape(-1))
                minibatch_returns = returns[minibatch_segments].reshape(-1, component_count)
                minibatch_masks = masks[minibatch_segments].reshape(-1, 1).float()
                row_losses = F.binary_cross_entropy_with_logits(fit_logits, minibatch_returns, reduction="none")
                loss = (row_losses * minibatch_masks).sum() / (minibatch_masks.sum() * component_count)
                self.optimizer.zero_grad()
                loss.backward()
                self._average_gradients_across_ranks()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                update_count += 1
                loss_sum += loss.detach()
                residuals = minibatch_returns - torch.sigmoid(fit_logits.detach())
                residual_square_sum += (residuals.square() * minibatch_masks).sum(dim=0)

        stats = {"risk_critic_updates": update_count}
        if update_count == 0:
            return stats
        stats["risk_critic_loss"] = loss_sum.item() / update_count
        fitted_returns = returns[valid_segments][masks[valid_segments]]
        return_variances = fitted_returns.var(dim=0, unbiased=False)
        mean_square_residuals = residual_square_sum / (fitted_returns.shape[0] * self.update_epochs)
        for component_idx, component_name in RISK_COMPONENT_NAMES.items():
            return_variance = return_variances[component_idx].item()
            explained_variance = float("nan")
            if return_variance > 0.0:
                explained_variance = 1.0 - mean_square_residuals[component_idx].item() / return_variance
            stats[f"risk_critic_explained_variance_{component_name}"] = explained_variance
        return stats

    def state_dict(self):
        state = {
            "version": RISK_STATE_VERSION,
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.lagrangian is not None:
            state["lagrangian"] = self.lagrangian.state_dict()
        if self.crash_lagrangian is not None:
            state["crash_lagrangian"] = self.crash_lagrangian.state_dict()
        return state

    def load_state_dict(self, state):
        if state.get("version") != RISK_STATE_VERSION:
            raise ValueError(f"risk state is not version {RISK_STATE_VERSION}")
        if (self.lagrangian is None) != ("lagrangian" not in state):
            raise ValueError("risk.lagrangian.enabled does not match the resumed run's risk state")
        if (self.crash_lagrangian is None) != ("crash_lagrangian" not in state):
            raise ValueError("risk.lagrangian.crash.enabled does not match the resumed run's risk state")
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.lagrangian is not None:
            self.lagrangian.load_state_dict(state["lagrangian"])
        if self.crash_lagrangian is not None:
            self.crash_lagrangian.load_state_dict(state["crash_lagrangian"])
