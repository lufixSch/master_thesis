from argparse import ArgumentParser
import json
from pathlib import Path

from numpy.random import RandomState
import torch
import numpy as np
import matplotlib.pyplot as plt

from ..training import torch_deterministic, PredictionTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import DeepMultiVariablePredictor, Classifier, Regressor, ProbVAE
from ..plot import savefig, roc_curve, prc_curve, prediction_error, prediction_sequence, set_font_sizes

from .util import savemetrics, pick_patient_groups, title_from_column


def calculate_fpr(
    targets: dict[str, np.ndarray], predictions: dict[str, np.ndarray]
) -> dict[str, float]:
    """Calculate false positive rate for each predictor"""

    result = {}
    for name, target in targets.items():
        prediction = predictions[name]
        target = target.reshape(-1)

        if max(prediction) > 1:
            print(
                f"WARNING: FPR for multi class labels is currently not supported ({name})"
            )
            continue

        fp = np.sum((prediction == 1) & (target == 0))
        tn = np.sum((prediction == 0) & (target == 0))
        tp = np.sum((prediction == 1) & (target == 1))
        fn = np.sum((prediction == 0) & (target == 1))

        result[name] = float(fp / (fp + tn)) or 0.0

    return result


def display_classifier_performance(
    save_dir: Path,
    vae: ProbVAE,
    classifiers: dict[str, Classifier],
    input: torch.Tensor,
    input_static: torch.Tensor,
    targets: dict[str, np.ndarray],
    rng: RandomState = RandomState(),
):
    """Display performance of classifiers"""

    set_font_sizes(12, 22, 18)

    z = vae.encode(input, input_static).mean
    prediction_probs = {
        name: classifier.prob(z) for name, classifier in classifiers.items()
    }
    predictions = {
        name: classifier.predict(z) for name, classifier in classifiers.items()
    }

    prediction_probs = {
        k: p.flatten(0, 1).cpu().numpy() for k, p in prediction_probs.items()
    }
    predictions = {k: p.flatten(0, 1).cpu().numpy() for k, p in predictions.items()}
    targets = {k: t for k, t in targets.items() if k in classifiers.keys()}

    roc_score = roc_curve(targets, prediction_probs, title=None)
    savefig(save_dir / "roc_curve.pdf")
    plt.clf()

    prc_score = prc_curve(targets, prediction_probs, title=None)
    savefig(save_dir / "prc_curve.pdf")
    plt.clf()

    fpr_score = calculate_fpr(targets, predictions)

    for name in roc_score.keys():
        print(
            f"{name:28}| Mean: {targets[name].mean():.4} PRC: {prc_score[name]:.4}, ROC: {roc_score[name]:.4}, FPR: {fpr_score[name]}"
        )
    savemetrics(
        save_dir / "classification_scores.json", {"roc": roc_score, "prc": prc_score}
    )


def display_regressor_performance(
    save_dir: Path,
    vae: ProbVAE,
    regressors: dict[str, Regressor],
    input: torch.Tensor,
    input_static: torch.Tensor,
    labels: torch.Tensor,
    targets: dict[str, np.ndarray],
    rng: RandomState = RandomState(),
):
    """Display performance of classifiers"""

    set_font_sizes(12, 22, 18)

    z = vae.encode(input, input_static).mean
    predictions = {name: regressor.predict(z) for name, regressor in regressors.items()}

    predictions_flat = {
        k: p.flatten(0, 1).cpu().numpy() for k, p in predictions.items()
    }
    predictions = {k: p.cpu().numpy() for k, p in predictions.items()}
    targets = {k: t for k, t in targets.items() if k in regressors.keys()}

    prediction_mse, prediction_median = prediction_error(targets, predictions_flat, title=None)
    savefig(save_dir / "prediction_error.pdf")
    plt.clf()

    mortality_rate = labels[:, -1, 0].cpu().numpy()
    patients, patients_expired = pick_patient_groups(3, list(mortality_rate), rng)
    print(f"Picked Patients:           {patients}")
    print(f"Picked Patients (Expired): {patients_expired}")

    seq_patients = [patients_expired[0], patients[0], patients[1]]
    for key, target in targets.items():
        target = target.reshape(input.shape[0], input.shape[1], -1)[seq_patients]
        prediction = predictions[key][seq_patients]

        prediction_sequence(
            target,
            prediction,
            names=[f"Patient {idx}" for idx in seq_patients],
            legend=False
        )
        savefig(save_dir / f"prediction_sequence_{key}.pdf")

        # Same Plot without ylabels and ticks for side by side
        prediction_sequence(
            target,
            prediction,
            legend=False,
            ylabels=False
        )
        savefig(save_dir / f"prediction_sequence_{key}_no_label.pdf")

    for name in prediction_mse.keys():
        print(f"{name:28}| MSE: {prediction_mse[name]:.4}, Median: {prediction_median[name]:.4}")
    savemetrics(save_dir / "prediction.json", {"mse": prediction_mse, "median": prediction_median})


def main():
    """Display Quality/Performance of prediction models using different metrics"""

    parser = ArgumentParser()

    parser.add_argument(
        "name", help="Name of the Model (will be used as base to save plots)"
    )
    parser.add_argument("model", type=Path, help="Path to the model checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to the training_config.json (Will search in the same directory as the model checkpoint if not provided)",
    )
    parser.add_argument(
        "--label-config",
        type=Path,
        help="Path to the label configuration file (Will search in the model directory or create new by default)",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=torch.accelerator.current_accelerator(),
        help="Device to use for model (usually cpu or cuda)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "test_data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "prediction",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for pseudo random processes excluding torch. (Default: Based on the random seed in the training config)",
    )

    args = parser.parse_args()

    save_dir: Path = args.plots / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model_chkp: Path = args.model
    model_dir = model_chkp.parent

    config_path = args.config or model_dir / "training_config.json"
    conf = PredictionTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    label_config_path: Path = args.label_config or model_dir / "label_config.json"
    with open(label_config_path, "r") as f:
        label_config = json.load(f)

    with open(save_dir / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)

    # Build slices from label config
    label_slices = {
        name: slice(*slices) for name, (_, _, slices) in label_config.items()
    }

    # Torch configuration
    torch_deterministic(conf.random_seed)
    rng = np.random.RandomState(
        args.seed or conf.random_seed % (2**32)
    )  # limit seed to np maximum

    print("Loading Data...")

    test_data = eICUDataset(args.data)
    input = test_data._timeseries.to(args.device)
    input_static = test_data._static.to(args.device)
    labels = test_data._labels.to(args.device)

    targets = {
        k: labels[:, :, slice].flatten(0, 1).cpu().numpy()
        for k, slice in label_slices.items()
    }

    print("Loading Model...")
    model = (
        DeepMultiVariablePredictor.load(
            args.model,
            args.device,
        )[0]
        .eval()
        .to(args.device)
    )

    with torch.no_grad():
        display_classifier_performance(
            save_dir,
            model.vae,
            {k: m for k, m in model.predictor.predictor_items if isinstance(m, Classifier)},
            input,
            input_static,
            targets,
            rng,
        )
        display_regressor_performance(
            save_dir,
            model.vae,
            {k: m for k, m in model.predictor.predictor_items if isinstance(m, Regressor)},
            input,
            input_static,
            labels,
            targets,
            rng,
        )


if __name__ == "__main__":
    main()
