# ts-impute

Missing-value imputation for time series. Sensors drop out, loggers reboot,
radios lose packets, and most downstream models (forecasters, anomaly
detectors, control loops) expect a complete, evenly sampled series.

This repo builds imputers from classical baselines up to state-space
smoothing and a small learned model, and scores every one of them with the
same gap-masking benchmark on real sensor data. Work in progress.
