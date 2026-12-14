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
RISK_STATE_VERSION = 2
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


def distributed_collision_rate(latent_costs, terminals):
    """Latent events per episode end over the rollout, capped at 1."""
    totals = torch.stack([latent_costs.sum().double(), terminals.sum().double()])
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    if totals[1].item() == 0:
        return 0.0
    return min(1.0, (totals[0] / totals[1]).item())


def distributed_standardize(values, masks):
    mean = distributed_masked_mean(values, masks)
    std = distributed_masked_mean((values.double() - mean).square(), masks).sqrt()
    return ((values - mean.float()) / (std.float() + ADVANTAGE_STD_EPSILON)).masked_fill(~masks, 0.0)


def trim_to_global_minimum(indices, generator):
    """Equal row counts on every rank, so ranks take the same number of averaged critic steps."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
        return indices
    global_count = torch.tensor([indices.numel()], device=indices.device)
    torch.distributed.all_reduce(global_count, op=torch.distributed.ReduceOp.MIN)
    keep = torch.randperm(indices.numel(), generator=generator)[: global_count.item()]
    return indices[keep.to(indices.device)]


def gather_observation_windows(observations, history_prefix, flat_indices, horizon):
    """[N, history_steps, obs] windows, oldest first: earlier rollout rows, then the segment's pre-rollout prefix."""
    prior_steps = history_prefix.shape[1]
    segment_indices = flat_indices // horizon
    time_indices = flat_indices % horizon
    window_steps = []
    for steps_back in range(prior_steps, 0, -1):
        source_times = time_indices - steps_back
        rollout_steps = observations[segment_indices, source_times.clamp(min=0)]
        prefix_steps = history_prefix[segment_indices, (source_times + prior_steps).clamp(max=prior_steps - 1)]
        in_rollout = (source_times >= 0).view(-1, *([1] * (observations.dim() - 2)))
        window_steps.append(torch.where(in_rollout, rollout_steps, prefix_steps))
    window_steps.append(observations[segment_indices, time_indices])
    return torch.stack(window_steps, dim=1)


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

    def refresh_embeddings(self, critic, amp_context):
        """Re-embed the stored observations after a critic update, so rollout windows match the current weights."""
        if self.prior_steps == 0:
            return
        agent_count = self.observations.shape[0]
        flat_observations = self.observations.reshape(agent_count * self.prior_steps, -1)
        flat_embeddings = self.embeddings.view(agent_count * self.prior_steps, -1)
        with torch.no_grad(), amp_context:
            for start in range(0, flat_observations.shape[0], EMBEDDING_REFRESH_CHUNK_ROWS):
                end = start + EMBEDDING_REFRESH_CHUNK_ROWS
                flat_embeddings[start:end] = critic.embed(flat_observations[start:end].float()).float()


class RiskLagrangian:
    """lambda = softplus(parameter), raised while the measured risk exceeds the fixed, EWMA or EWAF threshold."""

    def __init__(self, lagrangian_config, device):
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
        initial_parameter = math.log(math.expm1(lagrangian_config["lambda_initial"]))
        self.lambda_parameter = torch.tensor(initial_parameter, device=device, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.lambda_parameter], lr=lagrangian_config["lambda_learning_rate"])

    @property
    def multiplier(self):
        return F.softplus(self.lambda_parameter.detach()).item()

    def threshold(self):
        if self.threshold_mode == THRESHOLD_MODE_FIXED:
            return self.cost_limit
        if self.threshold_mode == THRESHOLD_MODE_EWMA:
            return max(self.min_cost_limit, (1.0 - self.ewma_tightening) * self.risk_forecast)
        return self.ewaf_threshold

    def update(self, measured_risk, collision_rate):
        threshold = self.threshold()
        lambda_loss = -F.softplus(self.lambda_parameter) * (measured_risk - threshold)
        self.optimizer.zero_grad()
        lambda_loss.backward()
        self.optimizer.step()
        stats = {"risk_lambda": self.multiplier, "risk_threshold": threshold}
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

    def combine_advantages(self, task_advantages, risk_advantages, masks):
        """(A_task - lambda * A_risk) / (1 + lambda) over separately standardized advantages, so lambda is unitless."""
        multiplier = self.multiplier
        task_advantages = distributed_standardize(task_advantages, masks)
        risk_advantages = distributed_standardize(risk_advantages, masks)
        return ((task_advantages - multiplier * risk_advantages) / (1.0 + multiplier)).masked_fill(~masks, 0.0)

    def state_dict(self):
        return {
            "lambda_parameter": self.lambda_parameter.detach().clone(),
            "optimizer": self.optimizer.state_dict(),
            "risk_forecast": self.risk_forecast,
            "ewaf_threshold": self.ewaf_threshold,
            "ewaf_keep_weight": self.ewaf_keep_weight,
            "ewaf_adapt_weight": self.ewaf_adapt_weight,
            "previous_measured_risk": self.previous_measured_risk,
        }

    def load_state_dict(self, state):
        with torch.no_grad():
            self.lambda_parameter.copy_(state["lambda_parameter"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.risk_forecast = state["risk_forecast"]
        self.ewaf_threshold = state["ewaf_threshold"]
        self.ewaf_keep_weight = state["ewaf_keep_weight"]
        self.ewaf_adapt_weight = state["ewaf_adapt_weight"]
        self.previous_measured_risk = state["previous_measured_risk"]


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
        self.use_value_bootstrapping = train_config["use_value_bootstrapping"]
        self.max_grad_norm = train_config["max_grad_norm"]
        # each window runs the backbone history_steps times, so a window minibatch costs one PPO minibatch
        self.minibatch_windows = max(1, minibatch_size // critic.history_steps)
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
            self.lagrangian = RiskLagrangian(risk_config["lagrangian"], device)
        if torch.distributed.is_initialized():
            for parameter in critic.parameters():
                torch.distributed.broadcast(parameter.data, src=0)

    def begin_rollout(self):
        self.history.refresh_embeddings(self.critic, self.amp_context)

    def record_step(self, agents, batch_rows, step_idx, observations, action_logits, costs, truncated, episode_ended):
        with torch.no_grad():
            with self.amp_context:
                embeddings = self.critic.embed(observations)
            history_lengths = self.history.lengths[agents]
            cost_logits = self.critic.risk_logits(self.history.embedding_windows(agents, embeddings), history_lengths)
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

    def update(self, observations, actions, terminals, masks):
        """Fit the critic and step lambda; returns (combined risk advantages or None without a Lagrangian, stats)."""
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
        collision_rate = distributed_collision_rate(self.costs[:, :, binding.RISK_LATENT_IDX], terminals)
        stats["risk_collision_rate"] = collision_rate
        stats.update(self.lagrangian.update(measured_risk, collision_rate))
        risk_advantages = (advantages * self.component_weights).sum(dim=2)
        stats["risk_advantage_abs_mean"] = distributed_masked_mean(risk_advantages.abs(), masks).item()
        return risk_advantages, stats

    def combine_advantages(self, task_advantages, risk_advantages, masks):
        return self.lagrangian.combine_advantages(task_advantages, risk_advantages, masks)

    def _average_gradients_across_ranks(self):
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return
        world_size = torch.distributed.get_world_size()
        for parameter in self.critic.parameters():
            torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
            parameter.grad /= world_size

    def _fit_critic(self, observations, actions, returns, masks):
        component_count = returns.shape[2]
        flat_returns = returns.reshape(-1, component_count)
        flat_actions = actions.reshape(-1)
        flat_lengths = self.history_lengths.reshape(-1)
        valid_indices = trim_to_global_minimum(
            torch.nonzero(masks.reshape(-1), as_tuple=False).flatten(), self.generator
        )
        valid_count = valid_indices.numel()
        update_count = 0
        loss_sum = torch.zeros((), device=flat_returns.device)
        residual_square_sum = torch.zeros(component_count, device=flat_returns.device)
        for _ in range(self.update_epochs):
            permutation = torch.randperm(valid_count, generator=self.generator).to(valid_indices.device)
            shuffled_indices = valid_indices[permutation]
            for start in range(0, valid_count, self.minibatch_windows):
                minibatch_indices = shuffled_indices[start : start + self.minibatch_windows]
                observation_windows = gather_observation_windows(
                    observations, self.history_prefix, minibatch_indices, self.horizon
                )
                with self.amp_context:
                    cost_logits = self.critic(observation_windows.float(), flat_lengths[minibatch_indices])
                fit_logits = drive_torch.taken_cost_logits(cost_logits.float(), flat_actions[minibatch_indices])
                minibatch_returns = flat_returns[minibatch_indices]
                loss = F.binary_cross_entropy_with_logits(fit_logits, minibatch_returns)
                self.optimizer.zero_grad()
                loss.backward()
                self._average_gradients_across_ranks()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                update_count += 1
                loss_sum += loss.detach()
                residual_square_sum += (minibatch_returns - torch.sigmoid(fit_logits.detach())).square().sum(dim=0)

        stats = {"risk_critic_updates": update_count}
        if update_count == 0:
            return stats
        stats["risk_critic_loss"] = loss_sum.item() / update_count
        return_variances = flat_returns[valid_indices].var(dim=0, unbiased=False)
        mean_square_residuals = residual_square_sum / (valid_count * self.update_epochs)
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
        return state

    def load_state_dict(self, state):
        if state.get("version") != RISK_STATE_VERSION:
            raise ValueError(f"risk state is not version {RISK_STATE_VERSION}")
        if (self.lagrangian is None) != ("lagrangian" not in state):
            raise ValueError("risk.lagrangian.enabled does not match the resumed run's risk state")
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.lagrangian is not None:
            self.lagrangian.load_state_dict(state["lagrangian"])
