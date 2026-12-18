import argparse
import os
import time

import cv2
import torch
import torch.nn.functional as F

from src.custom_level import CustomLevelEnv, model_matches_level
from src.env import window_event
from src.model import PPO


def get_args():
    parser = argparse.ArgumentParser("Run a trained PPO model on a custom level")
    parser.add_argument("--level", required=True)
    parser.add_argument("--model", default="trained_models/ppo_super_mario_bros_1_1")
    parser.add_argument("--output", default="output/custom_level.mp4")
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--control", choices=("agent", "manual", "right"), default="agent")
    return parser.parse_args()


def test(opt):
    if opt.control == "agent" and not model_matches_level(opt.model, opt.level):
        raise RuntimeError(
            "The selected model was not trained for this level. "
            "Click Train Custom in the GUI or choose a matching model."
        )
    env = CustomLevelEnv(opt.level)
    model = None
    if opt.control == "agent":
        model = PPO(4, 7)
        model.load_state_dict(torch.load(opt.model, map_location="cpu"))
        model.eval()

    os.makedirs(os.path.dirname(opt.output) or ".", exist_ok=True)
    writer = cv2.VideoWriter(
        opt.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        opt.fps,
        (256, 240),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create output video")

    state = torch.from_numpy(env.reset())
    done = False
    window_created = False
    try:
        for _ in range(opt.max_steps):
            frame_start = time.time()
            key = 255
            if window_created:
                key, close_requested = window_event("Custom Level PPO")
                if close_requested:
                    print("Simulation closed")
                    break
            if opt.control == "agent":
                with torch.no_grad():
                    logits, _ = model(state)
                    action = torch.argmax(F.softmax(logits, dim=1)).item()
            elif opt.control == "right":
                action = 1
            else:
                action = {
                    ord("a"): 6,
                    ord("d"): 1,
                    ord("w"): 5,
                    ord(" "): 5,
                    ord("j"): 5,
                    ord("k"): 2,
                    81: 6,
                    82: 5,
                    83: 1,
                }.get(key, 0)
            state_np, _, done, info = env.step(action)
            state = torch.from_numpy(state_np)
            frame = env.render()
            cv2.putText(
                frame,
                "Action {} | x={} y={}".format(action, info["x_pos"], info["y_pos"]),
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
            cv2.imshow("Custom Level PPO", frame)
            window_created = True
            if done:
                print("Custom level completed" if info["flag_get"] else "Custom level run ended")
                break
            remaining = 1.0 / opt.fps - (time.time() - frame_start)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        writer.release()
        env.close()


if __name__ == "__main__":
    test(get_args())
