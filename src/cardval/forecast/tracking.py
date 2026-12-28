"""Log a backtest to a local MLflow database. The Parquet predictions stay the source of truth."""

import logging
import os
from pathlib import Path

from cardval.forecast import metrics, segments, splits
from cardval.forecast.backtest import MODELS, BacktestResult
from cardval.forecast.metrics import average_folds, score_folds
from cardval.storage import DataPaths

EXPERIMENT = "baselines"


def log_backtest(paths: DataPaths, result: BacktestResult, report: str) -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # read when mlflow is imported
    import mlflow

    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.WARNING)
    folder: Path = paths.mlflow.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{folder / 'mlflow.db'}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(EXPERIMENT, artifact_location=(folder / "files").as_uri())
    )

    scores = score_folds(result.predictions)
    average = {row["model"]: row for row in average_folds(scores).to_dicts()}
    params = {
        "folds": result.folds.height,
        "first_test_day": result.folds["test_start"][0],
        "last_test_day": result.folds["test_end"][-1],
        "min_history_days": splits.MIN_HISTORY_DAYS,
        "min_price": segments.MIN_PRICE,
        "bootstrap_block": metrics.BOOTSTRAP_BLOCK,
    }
    for model in MODELS:
        run_id = client.create_run(experiment_id, run_name=model.name).info.run_id
        for name, value in params.items():
            client.log_param(run_id, name, value)
        for name in ("mae", "pinball", "coverage", "width"):
            client.log_metric(run_id, name, average[model.name][name])
        for row in scores.rows(named=True):
            if row["model"] == model.name:
                client.log_metric(run_id, "fold_mae", row["mae"], step=row["fold"])
        client.log_text(run_id, report, "report.txt")
        client.set_terminated(run_id)
