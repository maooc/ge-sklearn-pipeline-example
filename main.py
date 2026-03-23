#!/usr/bin/env python

import sys
import pandas as pd
import numpy as np
from joblib import load

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, KBinsDiscretizer, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

import great_expectations as ge
from datetime import datetime

from lib.constants import *
from lib.transformers import ftransformer_cut

if __name__ == "__main__":

    # Check if the user supplied any cases which demonstrate the ability for
    # Great Expectations to catch differences in what is expected from the data
    if len(sys.argv) == 2:
        passed_scenario = sys.argv[1]
    else:
        passed_scenario = None

    # Create our great_expectations context
    context = ge.data_context.DataContext()

    # Validate raw data -------------------------------------------------------------------
    # Check that the data inputs are what we expect before preprocessing and modeling
    # NOTE: The expectations for this data asset were defined in the
    # file entitled ''. That file must be run to create and save the expectation
    # suite that is being used here to validate the new batches.
    if passed_scenario == 'missing-column':
        raw_dat = pd.read_csv('scenarios/raw-data-missing-column.csv')
    else:
        raw_dat = pd.read_csv('data/raw-data.csv')
    data_asset_name = "raw-data"
    expectation_suite_name = "default"
    batch = context.get_batch(data_asset_name, expectation_suite_name, raw_dat)
    run_id = datetime.utcnow().isoformat().replace(":", "") + "Z"
    validation_result_raw_dat = batch.validate(run_id=run_id)

    if validation_result_raw_dat["success"]:
        print('Successfully validated raw data.')
    else:
        print('The following raw data expectations failed:')
        for k in validation_result_raw_dat['results']:
            if not k['success']:
                print(k['expectation_config'])

    assert validation_result_raw_dat["success"]

    # Transform data ----------------------------------------------------------------------
    # Now proceed to transform the data before modeling it using the concept of
    # a scikit-learn pipeline which chains together "transformers"

    # Create transformers - ColumnTransformer will handle fitting automatically
    ohe = OneHotEncoder(categories=[SPECIES, COLOR], drop='first', sparse=False)
    oe = OrdinalEncoder(categories=[BEAK_RATIO])
    ft = FunctionTransformer(ftransformer_cut,
                             kw_args={'bins': np.linspace(0, 1, 5)})

    # Handle wing_density transformer differently based on scenario
    if passed_scenario == 'different-transformer':
        # Load an unexpected pre-fitted transformer that bins wing_density into 4 quantiles
        # Wrap in FunctionTransformer to prevent re-fitting
        pre_fitted_kbd = load('./scenarios/kbd.joblib')
        kbd = FunctionTransformer(lambda X: pre_fitted_kbd.transform(X), validate=True)
    else:
        # Create a transformer to bin wing_density into 2 quantiles
        kbd = KBinsDiscretizer(n_bins=2, encode='ordinal', strategy='quantile')

    # ColumnTransformer creates a flat, intuitive mapping of transformers to columns
    # No manual column selection or separate fit calls needed - it's all handled automatically
    preprocess_pipeline = ColumnTransformer(
        transformers=[
            ("ohe", ohe, ['species', 'color']),
            ("oe", oe, ['beak_ratio']),
            ("ft", ft, ['claw_length']),
            ("kbd", kbd, ['wing_density']),
            ("label", 'passthrough', ['weight'])
        ]
    )

    # ColumnTransformer handles fit and transform in a single call
    # NOTE: The transformers are fitted based on the data loaded here when
    # main.py is run, but could be pickled and loaded so that they are
    # consistent across runs and batches.
    modeling_dat = preprocess_pipeline.fit_transform(raw_dat)

    # Convert the numpy ndarray to a dataframe to write out as CSV and
    # check the expectations
    modeling_cols = ['V' + str(x) for x in range(modeling_dat.shape[1])]
    modeling_dat_as_df = pd.DataFrame(modeling_dat, columns=modeling_cols)
    modeling_dat_as_df.to_csv('./output/modeling-data.csv', index=False)

    # Validate modeling data ---------------------------------------------------------------
    # Check that the transformed data are what we expect before modeling
    # NOTE: The expectations for this data asset were defined in the
    # file entitled ''. That file must be run to create and save the expectation
    # suite that is being used here to validate the new batches.
    data_asset_name = "modeling-data"
    expectation_suite_name = "default"
    batch = context.get_batch(data_asset_name, expectation_suite_name, modeling_dat_as_df)
    validation_result_modeling_dat = batch.validate(run_id=run_id)

    if validation_result_modeling_dat["success"]:
        print('Successfully validated modeling data.')
    else:
        print('The following modeling data expectations failed:')
        for k in validation_result_modeling_dat['results']:
            if not k['success']:
                print(k['expectation_config'])

    assert validation_result_modeling_dat["success"]

    # Model the data -----------------------------------------------------------------------
    # Split up the data into train and test, assuming last column is target
    X = modeling_dat[:, :-1]
    y = modeling_dat[:, -1]
    X_train, X_test, \
        y_train, y_test = train_test_split(X, y,
                                           train_size=0.75,
                                           test_size=0.25,
                                           random_state=21)

    # Build the final estimator step of our pipeline
    # NOTE: This estimator does not need to be its own pipeline but for consistency
    # against the preprocessing pipeline
    rf = RandomForestRegressor(n_estimators=100, random_state=22)
    modeling_pipeline = Pipeline([('rf', rf)])

    # Tune the RandomForest parameters and make some predictions on the holdout test dataset
    # NOTE: The choice of parameters and two fold cross validation are purely for
    # demonstration to work with this small training dataset
    param_grid = {'rf__n_estimators': [50, 100, 150], 'rf__max_depth': [10, 20, 30]}
    rf_cv = GridSearchCV(modeling_pipeline, param_grid, iid=False, cv=2)
    rf_cv.fit(X_train, y_train)
    rf_tuned_hyperparameters = rf_cv.best_params_

    if passed_scenario == 'holdout-outlier':
        # Update the test value to be a complete outlier so that the expectations
        # will not pass on the holdout error data.
        y_test[0] = 999.99

    # Save off the holdout predictions and errors
    y_pred_tuned_forest = rf_cv.predict(X_test)
    holdout_error_dat = pd.DataFrame({'actual': y_test, 'pred': y_pred_tuned_forest})
    holdout_error_dat['error'] = holdout_error_dat['actual'] - holdout_error_dat['pred']
    holdout_error_dat.to_csv('./output/holdout-error-data.csv', index=False)

    # Validate holdout errors ---------------------------------------------------------------
    # Check that the holdout errors are what we would typically see for this model
    # NOTE: The expectations for this data asset were defined in the
    # file entitled ''. That file must be run to create and save the expectation
    # suite that is being used here to validate the new batches.
    data_asset_name = "holdout-error-data"
    expectation_suite_name = "default"
    batch = context.get_batch(data_asset_name, expectation_suite_name, holdout_error_dat)
    validation_result_holdout_error_dat = batch.validate(run_id=run_id)

    if validation_result_holdout_error_dat["success"]:
        print('Successfully validated holdout error data.')
    else:
        print('The following holdout error data expectations failed:')
        for k in validation_result_holdout_error_dat['results']:
            if not k['success']:
                print(k['expectation_config'])

    assert validation_result_holdout_error_dat["success"]
