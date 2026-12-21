# Mario Game Solver

This project uses PyTorch and Proximal Policy Optimization (PPO) to learn controller actions from recent game frames. It includes an NES emulator for the original levels and a separate tile editor with a small platform simulator.

Start with the [presentation guide](PRESENTATION.md) for a spoken explanation, the code walkthrough and sample questions. The [revision sheet](output/pdf/Mario-PPO-Revision.pdf) is designed for printing.

## Run the demo

From this directory, use the project environment with Python 3.12.

```bash
source .venv/bin/activate
python gui.py
```

Choose **Existing Levels**, world **1**, stage **1**, action type **simple** and mode **test**. Use **Start** to run it. Press Q or Escape in the game window to quit. The default recording replaces `output/video_1_1.mp4`. For a separate recording, run this command instead.

```bash
python test.py --world 1 --stage 1 --output_path tmp/demo
```

For a fresh installation, use Python 3.12 with Tk support and a C++ compiler for the emulator. Run `python3.12 -m venv .venv`, activate the environment and run `python -m pip install -r requirements.txt`. The original emulator depends on NumPy 1.x and the older Gym interface. Gym may print maintenance and environment version warnings on startup.

## Custom levels

Open **Custom Level Editor** to load, draw and save a 32 × 15 grid. Each tile is 16 pixels square. Autosave writes to the selected path after 350 ms of inactivity, including after **New**. To preserve an existing level, turn Autosave off and save a copy under a new name before editing. Save pending changes before running with Autosave off.

* **manual** uses A and D to move, W, J or Space to jump, and K to move right while jumping. Arrow key support depends on OpenCV.
* **right** holds right for comparison.
* **agent** loads a model paired with the exact saved JSON file.

The bundled `custom_models/ppo_custom.level.json` identifies a different revision of the level from the supplied `default.json`. A mismatch warning protects against loading the wrong policy. Use a new model path when training that level.

```bash
python custom_test.py --level default.json --control manual --output tmp/manual.mp4
python custom_train.py --level default.json --model tmp/my_model --num-steps 100000
python custom_test.py --level default.json --model tmp/my_model --output tmp/my_run.mp4
```

Custom training starts from matching weights if available, otherwise from the selected base model, normally World 1 Stage 1. It starts with random weights if neither file is available. It saves the model and a companion `.level.json` file. Keep both with the unchanged level. The progress bar measures completed training steps. Success depends on the layout and learned policy.

## Train on the original game

```bash
python train.py --world 1 --stage 1 --num_processes 2 --lr 1e-4 --save_interval 10 --saved_path tmp/training
```

The trainer starts from random weights and runs until you stop it. This command saves every ten rollouts, replacing the previous checkpoint for that level in the selected directory. Use a separate folder to preserve the supplied models. Automatic saving is off when `--save_interval` is omitted, including in the GUI. Closing the preview stops only the preview. Use Ctrl+C or the GUI Stop button to stop training.

Run the regression checks from the repository root with `python -m unittest discover -s tests -v`.

## Original work and results

The original PPO implementation and pretrained level collection are credited to Viet Nguyen. See the [MIT license](LICENSE) and the [PPO paper](https://arxiv.org/abs/1707.06347). The original author reported completing 31 of 32 levels. There are 31 separate original level checkpoints, with no checkpoint for World 8 Stage 4. A local check using one greedy attempt per checkpoint reached the flag in 22 of 31 attempts. The [guide](PRESENTATION.md) explains the test conditions and limitations.

<details>
<summary>Original recorded examples</summary>

<p align="left">
  <img src="demo/video-1-1.gif" width="200">
  <img src="demo/video-1-2.gif" width="200">
  <img src="demo/video-1-3.gif" width="200">
  <img src="demo/video-1-4.gif" width="200"><br/>
  <img src="demo/video-2-1.gif" width="200">
  <img src="demo/video-2-2.gif" width="200">
  <img src="demo/video-2-3.gif" width="200">
  <img src="demo/video-2-4.gif" width="200"><br/>
  <img src="demo/video-3-1.gif" width="200">
  <img src="demo/video-3-2.gif" width="200">
  <img src="demo/video-3-3.gif" width="200">
  <img src="demo/video-3-4.gif" width="200"><br/>
  <img src="demo/video-4-1.gif" width="200">
  <img src="demo/video-4-2.gif" width="200">
  <img src="demo/video-4-3.gif" width="200">
  <img src="demo/video-4-4.gif" width="200"><br/>
  <img src="demo/video-5-1.gif" width="200">
  <img src="demo/video-5-2.gif" width="200">
  <img src="demo/video-5-3.gif" width="200">
  <img src="demo/video-5-4.gif" width="200"><br/>
  <img src="demo/video-6-1.gif" width="200">
  <img src="demo/video-6-2.gif" width="200">
  <img src="demo/video-6-3.gif" width="200">
  <img src="demo/video-6-4.gif" width="200"><br/>
  <img src="demo/video-7-1.gif" width="200">
  <img src="demo/video-7-2.gif" width="200">
  <img src="demo/video-7-3.gif" width="200">
  <img src="demo/video-7-4.gif" width="200"><br/>
  <img src="demo/video-8-1.gif" width="200">
  <img src="demo/video-8-2.gif" width="200">
  <img src="demo/video-8-3.gif" width="200"><br/>
  <i>Sample results</i>
</p>

</details>

## Docker

The Dockerfile installs the same Python requirements in a PyTorch CUDA image. Mount the repository at the working directory and use a virtual display for OpenCV when the container has no desktop.

```bash
docker build -t mario-ppo .
docker run --rm -it -v "$PWD:/Super-mario-bros-PPO-pytorch" mario-ppo xvfb-run -a python test.py --output_path tmp/docker
```

Add `--gpus all` to the Docker run options on a configured NVIDIA host. The desktop demo and checks above were tested in the local Python environment. The container build was not tested here.
