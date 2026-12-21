#Game wrappers

import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
import setuptools  # Gym uses distutils on Python 3.12
import gym_super_mario_bros
from gym import Wrapper
from gym.spaces import Box
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, COMPLEX_MOVEMENT, RIGHT_ONLY
from nes_py.wrappers import JoypadSpace


WINDOW = "Super Mario Bros"
ACTIONS = {"simple": SIMPLE_MOVEMENT, "right": RIGHT_ONLY, "complex": COMPLEX_MOVEMENT}


def game(world, stage, actions):
    env = gym_super_mario_bros.make(f"SuperMarioBros-{world}-{stage}-v0")
    return JoypadSpace(env, actions)


def _reset(env):
    result = env.reset()
    return result[0] if isinstance(result, tuple) else result


def _step(env, action):
    result = env.step(action)
    if len(result) == 5:
        state, reward, terminated, truncated, info = result
        return state, reward, terminated or truncated, info
    return result


def open_video(path, fps=60):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 240))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video at {path}")
    return writer


def process_frame(frame):
    if frame is None:
        return np.zeros((1, 84, 84), dtype=np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (84, 84))
    return small[None].astype(np.float32) / 255


def window_event(window_name):
    try:
        key = cv2.waitKey(1) & 0xFF
        visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return 255, True
    return key, key in (27, ord("q"), ord("Q")) or visible < 1


def window_close_requested(window_name=WINDOW):
    _, closed = window_event(window_name)
    return closed


def wrong_route_7_4(x, y, previous_x):
    return (
        (506 <= x <= 832 and y > 127)
        or (832 < x <= 1064 and y < 80)
        or (1113 < x <= 1464 and y < 191)
        or (1579 < x <= 1943 and y < 191)
        or (1946 < x <= 1964 and y >= 191)
        or (1984 < x <= 2060 and not 127 <= y < 191)
        or (2114 < x < 2440 and y < 191)
        or x < previous_x - 500
    )


class CustomReward(Wrapper):
    def __init__(self, env, world, stage, monitor=None):
        super().__init__(env)
        self.observation_space = Box(0, 1, shape=(1, 84, 84), dtype=np.float32)
        self.level = (world, stage)
        self.video = monitor

    def reset(self):
        self.score = 0
        self.previous_x = 40
        return process_frame(_reset(self.env))

    def step(self, action):
        frame, reward, done, info = _step(self.env, action)
        if self.video:
            self.video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        reward += (info["score"] - self.score) / 40
        self.score = info["score"]
        if done:
            reward += 50 if info["flag_get"] else -50

        x, y = info["x_pos"], info["y_pos"]
        if self.level == (7, 4) and wrong_route_7_4(x, y, self.previous_x):
            reward -= 50
            done = True
        if self.level == (4, 4):
            if (x <= 1500 and y < 127) or (1588 <= x < 2380 and y >= 127):
                reward = -50
                done = True

        self.previous_x = x
        return process_frame(frame), reward / 10, done, info

    def close(self):
        if self.video:
            self.video.release()
        self.env.close()


class CustomSkipFrame(Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip
        self.observation_space = Box(0, 1, shape=(skip, 84, 84), dtype=np.float32)

    def reset(self):
        self.states = np.repeat(_reset(self.env), self.skip, axis=0)
        return self.states[None].copy()

    def step(self, action):
        total_reward = 0
        last_frames = []
        for i in range(self.skip):
            frame, reward, done, info = _step(self.env, action)
            total_reward += reward
            if done:
                return self.reset(), total_reward, True, info
            if i >= self.skip // 2:
                last_frames.append(frame)

        self.states[:-1] = self.states[1:]
        self.states[-1] = np.max(last_frames, axis=0)[0]
        return self.states[None].copy(), total_reward, False, info

    def render(self):
        frame = cv2.cvtColor(self.unwrapped.screen, cv2.COLOR_RGB2BGR)
        enlarged = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(WINDOW, enlarged)


def create_train_env(world, stage, actions, output_path=None, render_mode=None):
    env = game(world, stage, actions)
    video = open_video(output_path) if output_path else None
    return CustomSkipFrame(CustomReward(env, world, stage, video))


def run_game(connection, world, stage, actions, output_path):
    env = create_train_env(world, stage, actions, output_path)
    try:
        while True:
            action = connection.recv()
            if action == "reset":
                connection.send(env.reset())
            else:
                state, reward, done, _ = env.step(action)
                connection.send((state, reward, done))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        env.close()
        connection.close()


class MultipleEnvironments:
    def __init__(self, world, stage, action_type, num_envs, output_path=None):
        actions = ACTIONS[action_type]
        self.num_states = 4
        self.num_actions = len(actions)
        self.connections = []
        self.workers = []
        context = mp.get_context("spawn")
        for _ in range(num_envs):
            parent, child = context.Pipe()
            worker = context.Process(
                target=run_game, args=(child, world, stage, actions, output_path), daemon=True
            )
            worker.start()
            child.close()
            self.connections.append(parent)
            self.workers.append(worker)

    def reset(self):
        for connection in self.connections:
            connection.send("reset")
        states = [connection.recv() for connection in self.connections]
        return np.concatenate(states)

    def step(self, actions):
        for connection, action in zip(self.connections, actions):
            connection.send(action)
        results = [connection.recv() for connection in self.connections]
        states, rewards, dones = zip(*results)
        return np.concatenate(states), rewards, dones

    def close(self):
        for connection in self.connections:
            connection.close()
        for worker in self.workers:
            worker.join(timeout=1)
            if worker.is_alive():
                worker.terminate()
                worker.join()
