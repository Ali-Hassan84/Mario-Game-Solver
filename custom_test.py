import argparse
import time

import cv2

from src.custom_level import CustomLevelEnv
from src.env import SIMPLE_MOVEMENT, open_video, window_event
from src.level import model_matches_level
from src.model import PPO


WINDOW = "Custom Level PPO"
KEYS = {
    ord("a"): 6, 81: 6,
    ord("d"): 1, 83: 1,
    ord("w"): 5, ord(" "): 5, ord("j"): 5, 82: 5,
    ord("k"): 2,
}


def get_args():
    parser = argparse.ArgumentParser(description="Play a custom level")
    parser.add_argument("--level", required=True)
    parser.add_argument("--model", default="custom_models/ppo_custom")
    parser.add_argument("--output", default="output/custom_level.mp4")
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--control", choices=("agent", "manual", "right"), default="agent")
    return parser.parse_args()


def load_agent(opt):
    if not model_matches_level(opt.model, opt.level):
        raise RuntimeError(
            "The selected model was not trained for this level. "
            "Click Train Custom in the GUI or choose a matching model."
        )
    model = PPO(4, len(SIMPLE_MOVEMENT))
    model.load(opt.model)
    return model.eval()


def test(opt):
    model = load_agent(opt) if opt.control == "agent" else None
    env = CustomLevelEnv(opt.level)
    writer = open_video(opt.output, opt.fps)
    try:
        state = env.reset()
        for step in range(opt.max_steps):
            start = time.monotonic()
            key = None
            if step > 0:
                key, closed = window_event(WINDOW)
                if closed:
                    print("Simulation closed")
                    break

            if model is not None:
                action = model.choose_action(state)
            elif opt.control == "right":
                action = 1
            else:
                action = KEYS.get(key, 0)

            state, _, done, info = env.step(action)
            frame = env.render()
            label = f"Action {action} | x={info['x_pos']} y={info['y_pos']}"
            cv2.putText(frame, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            cv2.imshow(WINDOW, frame)
            if done:
                print("Custom level completed" if info["flag_get"] else "Custom level run ended")
                break
            elapsed = time.monotonic() - start
            time.sleep(max(0, 1 / opt.fps - elapsed))
    finally:
        writer.release()
        env.close()


if __name__ == "__main__":
    test(get_args())
