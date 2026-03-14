import os
import time
import numpy as np
import torch
from train import build_env, POLICY_LAYERS, CRITIC_LAYERS
from rlgym_ppo import Learner
import rlviser_py as rlviser

def watch_bot():
    # 1. Aggressive Cleanup to prevent AddrInUse
    print("🧹 Cleaning up old processes...")
    try:
        # Kill any existing rlviser
        os.system("taskkill /F /IM rlviser.exe /T 2>nul")
        # Give Windows a moment to release the UDP port
        time.sleep(2)
    except:
        pass

    print("🔍 Searching for brain...")
    def safe_rlviser_render(arena, tick_count):
        pad_states = [pad.get_state().is_active for pad in arena.get_boost_pads()]
        ball = arena.ball.get_state()
        ball_state = (
            float(ball.pos.x), float(ball.pos.y), float(ball.pos.z),
            float(ball.vel.x), float(ball.vel.y), float(ball.vel.z),
            float(ball.ang_vel.x), float(ball.ang_vel.y), float(ball.ang_vel.z)
        )
        car_data = []
        for car in arena.get_cars():
            car_state = car.get_state()
            car_config = car.get_config()
            car_tuple = (
                int(car.id), int(car.team),
                int(getattr(car_config, 'body_type', 0)),
                (
                    float(car_state.pos.x), float(car_state.pos.y), float(car_state.pos.z),
                    float(car_state.vel.x), float(car_state.vel.y), float(car_state.vel.z),
                    float(car_state.ang_vel.x), float(car_state.ang_vel.y), float(car_state.ang_vel.z),
                    *(getattr(car_state, 'rot_mat', [0.0]*9) if hasattr(car_state, 'rot_mat') else [0.0]*9),
                    float(getattr(car_state, 'boost', 0.0)),
                )
            )
            car_data.append(car_tuple)
        game_mode = getattr(arena, 'game_mode', 0)
        tick_rate = getattr(arena, 'tick_rate', 120.0)
        try:
            rlviser.render(
                tick_count,
                tick_rate,
                game_mode,
                pad_states,
                ball_state,
                car_data
            )
        except Exception as e:
            print(f"⚠️ rlviser_py.render serialization error: {e}")
    all_policies = []
    for r, d, files in os.walk('.'):
        for f in files:
            if f == 'PPO_POLICY.pt':
                all_policies.append(os.path.join(r, f))
            
    if not all_policies:
        print("❌ No brain files found!")
        return
        
    newest_policy_path = max(all_policies, key=os.path.getmtime)
    checkpoint_dir = os.path.dirname(newest_policy_path)
    
    print(f"✅ Found newest Brain: {checkpoint_dir}")
    print("🧠 Loading AI...")
    
    # We use Learner ONLY to load the policy state.
    # Note: rlgym-ppo's Learner creates a temporary env internally for shape checking.
    # This might trigger rlviser-py once.
    learner = Learner(
        build_env, 
        n_proc=1, 
        device="cpu",
        policy_layer_sizes=POLICY_LAYERS, 
        critic_layer_sizes=CRITIC_LAYERS,
        ts_per_iteration=1000, 
        exp_buffer_size=1000, 
        ppo_batch_size=1000, 
        ppo_minibatch_size=1000,
        checkpoint_load_folder=checkpoint_dir, 
        log_to_wandb=False
    )
    policy = learner.agent.policy
    policy.eval()
    print("🚗 Starting RocketSim environment and visualizer...")
    env = build_env()
    obs = env.reset()
    
    # Initialize rlviser boost pads (must be done after env is created)
    from rlgym_sim.utils import common_values
    try:
        rlviser.set_boost_pad_locations(common_values.BOOST_LOCATIONS)
    except Exception as e:
        print(f"⚠️ rlviser initialization warning: {e}")
    
    print("👀 Watcher active! A 3D window should open.")
    
    last_time = time.time()
    
    while True:
        # Target ~15 FPS to match the simulation's tick_skip
        now = time.time()
        elapsed = now - last_time
        if elapsed < (1 / 15.0):
            time.sleep(0.001)
            continue
        last_time = now

        obs_array = np.array(obs, dtype=np.float32)
        if len(obs_array.shape) == 1: 
            obs_array = np.expand_dims(obs_array, 0)

        with torch.no_grad():
            action, _ = policy.get_action(torch.tensor(obs_array), deterministic=True)

        if hasattr(action, 'numpy'):
            raw_action = action.numpy().flatten()
        else:
            raw_action = np.array(action).flatten()

        # Clip/Pad action for DiscreteAction parser (needs 8 values)
        if raw_action.size >= 8:
            action_array = raw_action[:8]
        else:
            action_array = np.zeros(8)
            action_array[:raw_action.size] = raw_action

        obs, reward, done, info = env.step(action_array)

        # Manual serialization and safe render
        safe_rlviser_render(env._game.arena, getattr(env, 'total_steps', 0))

        if done:
            obs = env.reset()

if __name__ == "__main__":
    watch_bot()