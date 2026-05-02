#!/usr/bin/env zsh
set -e

mkdir -p logs/univariate_stochastic_volatility
mkdir -p logs/multivariate_stochastic_volatility
mkdir -p logs/lorenz96

python3 src/examples/univariate_stochastic_volatility/main.py > logs/univariate_stochastic_volatility/one.log 2>&1
python3 src/examples/multivariate_stochastic_volatility/main.py 2 > logs/multivariate_stochastic_volatility/two.log 2>&1
python3 src/examples/multivariate_stochastic_volatility/main.py 5 > logs/multivariate_stochastic_volatility/five.log 2>&1
python3 src/examples/lorenz96/case_1/main.py > logs/lorenz96/case_1.log 2>&1
python3 src/examples/lorenz96/case_2/main.py > logs/lorenz96/case_2.log 2>&1
python3 src/examples/lorenz96/case_3/main.py > logs/lorenz96/case_3.log 2>&1
python3 src/examples/multivariate_stochastic_volatility/main.py 10 > logs/multivariate_stochastic_volatility/ten.log 2>&1
