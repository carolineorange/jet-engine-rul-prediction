# Jet Engine Remaining Useful Life Prediction

Predicting how many operating cycles a jet engine has left before failure, using multivariate sensor data from NASA's CMAPSS turbofan simulation. Team project for CS 7643 (Deep Learning), Georgia Tech, Summer 2025.

## What's here

`lstm_tcn.ipynb` is my part of the project: a bidirectional LSTM with attention and a temporal convolutional network (TCN), trained and compared on the FD001 subset. It runs on its own.

- **Input:** sliding windows of 30 cycles, with near-constant sensors removed
- **Target:** remaining cycles, capped at 125
- **Split:** by engine, so no engine appears in both training and validation

## Team

This was a team project with Vignesh Kousalya, who worked on ARIMA-based and RNN models, and Aditya Patel, who built an encoder-only Transformer. Their code is not included here.

## Results

The saved output shows training logs and validation error for both models. Run the last section with the NASA data to get test RMSE, MAE and the S-score, which penalizes late predictions more heavily than early ones.

## Running it

1. `pip install -r requirements.txt`
2. Download the CMAPSS turbofan dataset from the NASA Prognostics Data Repository.
3. Put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` next to the notebook.
