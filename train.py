"""
Semo RL Bot — Training Script
Hardware target: Ryzen 5 3500X (6C/6T) · 16GB DDR4 · RX 580 8GB (CPU training)

NOTE: The RX 580 is an AMD Polaris GPU — PyTorch CUDA won't work on it.
      Training runs on CPU, which is fine for rlgym_sim (it's a physics sim,
      not rendering full Rocket League). Adjust N_PROC if you want to free
      cores for other tasks.
"""

import rlgym_sim
from rlgym_sim.utils.reward_functions.combined_reward import CombinedReward
from rlgym_sim.utils.reward_functions.common_rewards.misc_rewards import (
    EventReward,
    VelocityReward,
    SaveBoostReward,
    AlignBallGoal,
)
from rlgym_sim.utils.reward_functions.common_rewards.player_ball_rewards import (
    VelocityPlayerToBallReward,
    FaceBallReward,
    LiuDistancePlayerToBallReward,
)
from rlgym_sim.utils.reward_functions.common_rewards.ball_goal_rewards import (
    VelocityBallToGoalReward,
    LiuDistanceBallToGoalReward,
)
from rlgym_sim.utils.terminal_conditions.common_conditions import (
    TimeoutCondition,
    GoalScoredCondition,
)
from rlgym_sim.utils.obs_builders.advanced_obs import AdvancedObs
from rlgym_sim.utils.action_parsers.discrete_act import DiscreteAction
from rlgym_sim.utils.state_setters.random_state import RandomState
from rlgym_ppo import Learner

# ═══════════════════════════════════════════════════════════════════════
#  HARDWARE-TUNED SETTINGS  (Ryzen 5 3500X · 6 cores · 16GB RAM)
# ═══════════════════════════════════════════════════════════════════════
N_PROC = 4                    # 4 sim workers → leaves 2 cores free for OS + PPO
TIMESTEPS_PER_ITER = 50_000   # Smaller batches = more frequent updates, less RAM
PPO_BATCH_SIZE = 50_000       # Matches ts_per_iter (one full pass per iteration)
PPO_MINIBATCH_SIZE = 25_000   # Mini-batch SGD within each PPO epoch
EXP_BUFFER_SIZE = 100_000     # Experience replay buffer (fits comfortably in 16GB)
DEVICE = "cpu"                # RX 580 has no CUDA support — CPU is the way

# ═══════════════════════════════════════════════════════════════════════
#  TRAINING HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════════════
PPO_EPOCHS = 3                # Fewer epochs to avoid overfitting each batch
POLICY_LR = 2e-4              # Slightly lower than default for stability
CRITIC_LR = 2e-4
PPO_ENT_COEF = 0.01           # Higher entropy → more exploration early on
GAE_GAMMA = 0.99              # Discount factor (standard)
GAE_LAMBDA = 0.95             # GAE lambda (standard)

POLICY_LAYERS = (256, 256, 256)
CRITIC_LAYERS = (256, 256, 256)

# ═══════════════════════════════════════════════════════════════════════
#  CHECKPOINTING & LOGGING
# ═══════════════════════════════════════════════════════════════════════
CHECKPOINT_FOLDER = "data/checkpoints/semo-rl-bot"
SAVE_EVERY_TS = 500_000       # Save a checkpoint every 500k timesteps
TIMESTEP_LIMIT = 1_000_000_000  # 1 billion total (stop whenever you want with 'q')
LOG_TO_WANDB = False          # Set True to enable Weights & Biases tracking

# ═══════════════════════════════════════════════════════════════════════
#  MATCH SETTINGS
# ═══════════════════════════════════════════════════════════════════════
TICK_SKIP = 8                 # Standard: 8 physics ticks per action (15 actions/sec)
GAME_TIMEOUT_SECS = 300       # 5-minute matches
EPISODE_TIMEOUT_TICKS = 225   # ~30 seconds of in-game time before forced reset


def build_reward() -> CombinedReward:
    """
    Multi-signal reward that teaches the bot step by step:
      1. Drive toward the ball and face it
      2. Push the ball toward the opponent's goal
      3. Score goals, make saves, take shots
      4. Don't waste boost
    """
    return CombinedReward.from_zipped(
        # — Continuous shaping rewards (small weights, always active) —
        (VelocityPlayerToBallReward(), 0.05),   # Drive toward the ball
        (FaceBallReward(),             0.01),   # Face the ball
        (LiuDistanceBallToGoalReward(), 1.0),   # Ball close to opponent goal = good
        (VelocityBallToGoalReward(),   0.5),    # Ball moving toward goal = good
        (AlignBallGoal(offense=1.0, defense=0.5), 0.25),  # Line up behind ball → goal

        # — Discrete event rewards (big spikes for important stuff) —
        (EventReward(
            goal=10.0,          # Scored a goal!
            team_goal=5.0,      # Teammate scored (future-proofing for 2v2/3v3)
            concede=-10.0,      # Got scored on (punishment)
            touch=0.5,          # Touched the ball
            shot=3.0,           # Took a shot on goal
            save=5.0,           # Made a save
            demo=1.0,           # Demolished an opponent
        ), 1.0),

        # — Resource management —
        (SaveBoostReward(),        0.01),   # Don't burn all your boost
    )


def build_env():
    """Create a single Rocket League sim instance."""
    return rlgym_sim.make(
        tick_skip=TICK_SKIP,
        spawn_opponents=False,        # 1v0 for now — simpler to learn basics
        team_size=1,
        terminal_conditions=[
            TimeoutCondition(EPISODE_TIMEOUT_TICKS),
            GoalScoredCondition(),
        ],
        reward_fn=build_reward(),
        obs_builder=AdvancedObs(),     # Rich observations (ball, player, boost pads)
        action_parser=DiscreteAction(),# Discrete actions work best with PPO
        state_setter=RandomState(      # Random starting positions → faster learning
            ball_rand_speed=True,
            cars_rand_speed=False,
            cars_on_ground=True,
        ),
    )


if __name__ == "__main__":
    print("=" * 60)
    print("  SEMO RL BOT — Training")
    print("  Hardware: Ryzen 5 3500X · 16GB DDR4 · CPU mode")
    print(f"  Workers: {N_PROC} | Batch: {PPO_BATCH_SIZE:,}")
    print(f"  LR: {POLICY_LR} | Entropy: {PPO_ENT_COEF}")
    print("=" * 60)
    print()

    learner = Learner(
        env_create_function=build_env,

        # Hardware
        n_proc=N_PROC,
        device=DEVICE,

        # Training loop
        ts_per_iteration=TIMESTEPS_PER_ITER,
        exp_buffer_size=EXP_BUFFER_SIZE,
        timestep_limit=TIMESTEP_LIMIT,

        # PPO
        ppo_batch_size=PPO_BATCH_SIZE,
        ppo_minibatch_size=PPO_MINIBATCH_SIZE,
        ppo_epochs=PPO_EPOCHS,
        ppo_ent_coef=PPO_ENT_COEF,

        # GAE
        gae_gamma=GAE_GAMMA,
        gae_lambda=GAE_LAMBDA,

        # Neural network
        policy_layer_sizes=POLICY_LAYERS,
        critic_layer_sizes=CRITIC_LAYERS,
        policy_lr=POLICY_LR,
        critic_lr=CRITIC_LR,

        # Checkpoints
        checkpoints_save_folder=CHECKPOINT_FOLDER,
        save_every_ts=SAVE_EVERY_TS,
        n_checkpoints_to_keep=5,

        # Logging
        log_to_wandb=LOG_TO_WANDB,
        wandb_project_name="semo-rl-bot",
        wandb_run_name="semo-training",
    
    )
    

    print("Training started! Press (p) to pause, (c) to checkpoint, (q) to save & quit.")
    print()
    learner.learn()