"""ByteLens: file-type classification from 512 byte-value features.

Modules
    features   deterministic byte-level feature engineering (R3 = 256-bin histogram + 58 statistics = 314 features)
    splitting  group-aware splitting (identical feature vectors never cross partitions)
    imbalance  training-only class-imbalance tools (class weights, SMOTE targets and resampling)
    metrics    multiclass evaluation metrics with explicit conventions
    ann        the ANN ("ANN D") definition, training procedure and frozen-model loader
    models     reference configurations of the Hybrid CNN + ANN and class-weighted LightGBM models
"""
