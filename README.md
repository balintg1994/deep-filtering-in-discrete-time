
# Deep filtering in discrete time.

This repository contains the implementation of the numerical experiments from my joint work with [Prof. Patrick Cheridito](https://people.math.ethz.ch/~patrickc/) on **Deep filtering in discrete time**, preprint available in my PhD thesis.

```
B. Binkert, P. Cheridito
Deep filtering in discrete time,
Preprint, 2026.
```

To run the code, start by building the Docker image:
```
sudo docker build -t deep-filtering:latest .
```
This builds all dependencies. You can then run the Docker image with an interactive `zsh` shell using the below command. Note that you need to mount a Docker Volume using the optional argument `-v $(pwd)/results:/workspace/results` so that you can access the generated results outside of Docker, in the `$(pwd)/results` folder of your local machine.
```
sudo docker run -it -v $(pwd)/results:/workspace/results deep-filtering:latest
```
From inside the Docker image, you can launch the code for `numerical-example` by running

```
python3 `path-to-main-file-corresponding-to-numerical-example`
```

You can alternatively run all numerical experiments by executing the `src/examples/run_experiments.sh` bash script.

**Acknowledgment**: The authors thank OpenAI's ChatGPT for help with writing and improving the codebase.
