FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

ENV PYTHONPATH=/workspace

WORKDIR /workspace

COPY src /workspace/src

RUN chmod +x /workspace/src/examples/run_experiments.sh

# Dependencies (additional to the ones included in the NVIDIA TensorFlow image)
RUN pip install --upgrade pip
RUN pip install tensorflow-probability==0.24.0
RUN pip install regex==2025.9.18
RUN pip install matplotlib==3.10.7
RUN pip install seaborn==0.13.2

RUN apt-get update && apt-get install -y zsh
ENTRYPOINT ["/bin/zsh"]
