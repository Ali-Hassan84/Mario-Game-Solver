#Live training preview

from multiprocessing import parent_process

import cv2

from src.env import ACTIONS, create_train_env, window_close_requested
from src.model import PPO


def preview(opt, training_model):
    actions = ACTIONS[opt.action_type]
    env = create_train_env(opt.world, opt.stage, actions)
    model = PPO(4, len(actions)).eval()
    parent = parent_process()
    try:
        while parent.is_alive():
            model.load_state_dict(training_model.state_dict())
            state = env.reset()
            previous_action = None
            repeats = 0
            for _ in range(opt.num_global_steps + 1):
                action = model.choose_action(state)
                state, _, done, _ = env.step(action)
                env.render()
                if window_close_requested() or not parent.is_alive():
                    return

                repeats = repeats + 1 if action == previous_action else 1
                previous_action = action
                if done or repeats >= opt.max_actions:
                    break
    finally:
        env.close()
        cv2.destroyAllWindows()
