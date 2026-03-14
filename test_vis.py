import RocketSim as rsim
import rlviser_py as rlviser
import time

def test():
    print("Initializing RocketSim...")
    arena = rsim.Arena(rsim.GameMode.SOCCAR)
    
    print("Setting boost pad locations...")
    # Standard locations for Soccar
    from rlgym_sim.utils import common_values
    rlviser.set_boost_pad_locations(common_values.BOOST_LOCATIONS)
    
    print("Waiting for rlviser to start (optional)...")
    
    tick = 0
    while tick < 100:
        arena.step(8)
        tick += 8
        
        pad_states = [pad.get_state().is_active for pad in arena.get_boost_pads()]
        ball = arena.ball.get_state()
        car_data = [] # Just ball for now
        
        print(f"Rendering tick {tick}...")
        try:
            rlviser.render(tick, 120.0, rsim.GameMode.SOCCAR, pad_states, ball, car_data)
        except Exception as e:
            print(f"Caught exception: {e}")
            break
            
        time.sleep(1/60)
    
    print("Test finished.")

if __name__ == "__main__":
    test()
