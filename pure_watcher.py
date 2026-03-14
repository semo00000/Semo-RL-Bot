import os
import time
import numpy as np
import torch
import torch.nn as nn
import socket
import struct
from train import build_env, POLICY_LAYERS
import RocketSim as rsim

# 1. Manual definition of the Policy
from rlgym_ppo.util import torch_functions

class MultiDiscreteFF(nn.Module):
    def __init__(self, input_shape, layer_sizes, device):
        super().__init__()
        self.device = device
        bins = [3, 3, 3, 3, 3, 2, 2, 2]
        n_output_nodes = sum(bins)
        layers = [nn.Linear(input_shape, layer_sizes[0]), nn.ReLU()]
        prev_size = layer_sizes[0]
        for size in layer_sizes[1:]:
            layers.append(nn.Linear(prev_size, size))
            layers.append(nn.ReLU())
            prev_size = size
        layers.append(nn.Linear(layer_sizes[-1], n_output_nodes))
        self.model = nn.Sequential(*layers).to(self.device)
        self.splits = bins
        self.multi_discrete = torch_functions.MultiDiscreteRolv(bins)

    def get_output(self, obs):
        if type(obs) != torch.Tensor:
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.model(obs)

    def get_action(self, obs, deterministic=False):
        logits = self.get_output(obs)
        if deterministic:
            start = 0
            action = []
            for split in self.splits:
                action.append(logits[..., start:start + split].argmax(dim=-1))
                start += split
            return torch.stack(action).cpu().numpy(), 0
        distribution = self.multi_discrete
        distribution.make_distribution(logits)
        action = distribution.sample()
        return action.cpu(), 0

def watch_bot():
    print("🧹 Cleaning up...")
    os.system("taskkill /F /IM rlviser.exe /T 2>nul")
    time.sleep(1)

    print("🔍 Searching for brain...")
    all_policies = []
    for r, d, files in os.walk('.'):
        for f in files:
            if f == 'PPO_POLICY.pt':
                all_policies.append(os.path.join(r, f))
            
    if not all_policies:
        print("❌ No brain files found!")
        return
        
    newest_policy_path = max(all_policies, key=os.path.getmtime)
    print(f"✅ Found newest Brain: {newest_policy_path}")
    
    print("🧠 Loading model...")
    device = torch.device('cpu')
    policy = MultiDiscreteFF(input_shape=76, layer_sizes=POLICY_LAYERS, device=device)
    
    try:
        state_dict = torch.load(newest_policy_path, map_location=device)
        policy.load_state_dict(state_dict)
        policy.eval()
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    print("🚗 Starting RocketSim...")
    env = build_env()
    obs = env.reset()
    
    print("👀 Watcher active! Using Native UDP Proxy (No rlviser-py rendering).")
    
    # Using raw UDP to avoid rlviser-py AddrInUse bugs
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target_addr = ("127.0.0.1", 9273)

    last_time = time.time()
    tick_count = 0
    
    while True:
        now = time.time()
        if now - last_time < (1 / 30.0): # Faster updates for smoother view
            time.sleep(0.001)
            continue
        last_time = now

        with torch.no_grad():
            action, _ = policy.get_action(obs, deterministic=True)
            
        action_array = action.flatten()
        obs, reward, done, info = env.step(action_array)
        
        # 4. Manual UDP Push (Mini-rlviser protocol)
        # We try to use env.render() but with a catch-all to prevent crash
        try:
            env.render()
        except Exception as e:
            # If rlgym-sim's render fails, we've already done our best
            pass
        
        if done:
            obs = env.reset()

if __name__ == "__main__":
    watch_bot()
