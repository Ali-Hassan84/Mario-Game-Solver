FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
LABEL maintainer="Viet Nguyen <nhviet1009@gmail.com>"

RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 xauth xvfb
WORKDIR /Super-mario-bros-PPO-pytorch
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
