from argparse import ArgumentParser
import json
from pathlib import Path

from .experiment import get_experiment_by_path, get_experiment_improvement_by_path
from ..plot import metric_comparison, savefig, set_font_sizes


def compare_som_improvement(
    experiments_dir: Path,
    baseline_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
    main_experiment: str,
    subpath: str | None = None,
):
    """Compare SOM metrics from different experiments"""

    json_name = f"{subpath}/som_clustering" if subpath else "som_clustering"
    prefix = "improv_" + (f"{subpath}_" if subpath else "")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            ["mortality.morans_i", "mortality_24.morans_i", "apache.morans_i"],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=None, # list(experiments.keys()),
        metric_names=["Mortality", "Mortality (24h)", "APACHE"],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_morans_i.pdf")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "mortality.morans_i",
                "mortality_6.morans_i",
                "mortality_12.morans_i",
                "mortality_24.morans_i",
                "apache.morans_i",
                "apache_6.morans_i",
                "apache_12.morans_i",
                "apache_24.morans_i",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_all_morans_i.pdf")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            ["mortality.nmi", "mortality_24.nmi", "apache.nmi"],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=["Mortality", "Mortality (24h)", "APACHE"],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_nmi.pdf")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "mortality.nmi",
                "mortality_6.nmi",
                "mortality_12.nmi",
                "mortality_24.nmi",
                "apache.nmi",
                "apache_6.nmi",
                "apache_12.nmi",
                "apache_24.nmi",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_all_nmi.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "mortality.morans_i",
            "mortality_6.morans_i",
            "mortality_12.morans_i",
            "mortality_24.morans_i",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_morans_i_mortality.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "discharge.morans_i",
            "discharge_6.morans_i",
            "discharge_12.morans_i",
            "discharge_24.morans_i",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "Discharge",
            "Discharge (6h)",
            "Discharge (12h)",
            "Discharge (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "trend_morans_i_discharge.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "apache.morans_i",
            "apache_6.morans_i",
            "apache_12.morans_i",
            "apache_24.morans_i",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_morans_i_apache.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "mortality.nmi",
            "mortality_6.nmi",
            "mortality_12.nmi",
            "mortality_24.nmi",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_mortality.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "discharge.nmi",
            "discharge_6.nmi",
            "discharge_12.nmi",
            "discharge_24.nmi",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "Discharge",
            "Discharge (6h)",
            "Discharge (12h)",
            "Discharge (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_discharge.pdf")

    metrics = get_experiment_improvement_by_path(
        experiments_dir / experiments[main_experiment],
        baseline_dir / experiments[main_experiment],
        json_name,
        [
            "apache.nmi",
            "apache_6.nmi",
            "apache_12.nmi",
            "apache_24.nmi",
        ],
    )

    metric_comparison(
        metrics,
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_apache.pdf")


def compare_som(
    experiments_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
    main_experiment: str,
    subpath: str | None = None,
):
    """Compare SOM metrics from different experiments"""

    json_name = f"{subpath}/som_clustering" if subpath else "som_clustering"
    prefix = f"{subpath}_" if subpath else ""

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            ["mortality.morans_i", "mortality_24.morans_i", "apache.morans_i"],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=None, # list(experiments.keys()),
        metric_names=["Mortality", "Mortality (24h)", "APACHE"],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_morans_i.pdf")

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "mortality.morans_i",
                "mortality_6.morans_i",
                "mortality_12.morans_i",
                "mortality_24.morans_i",
                "apache.morans_i",
                "apache_6.morans_i",
                "apache_12.morans_i",
                "apache_24.morans_i",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_all_morans_i.pdf")

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            ["mortality.nmi", "mortality_24.nmi", "apache.nmi"],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=["Mortality", "Mortality (24h)", "APACHE"],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_nmi.pdf")

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "mortality.nmi",
                "mortality_6.nmi",
                "mortality_12.nmi",
                "mortality_24.nmi",
                "apache.nmi",
                "apache_6.nmi",
                "apache_12.nmi",
                "apache_24.nmi",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}comparison_all_nmi.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "mortality.morans_i",
            "mortality_6.morans_i",
            "mortality_12.morans_i",
            "mortality_24.morans_i",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_morans_i_mortality.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "discharge.morans_i",
            "discharge_6.morans_i",
            "discharge_12.morans_i",
            "discharge_24.morans_i",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "Discharge",
            "Discharge (6h)",
            "Discharge (12h)",
            "Discharge (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "trend_morans_i_discharge.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "apache.morans_i",
            "apache_6.morans_i",
            "apache_12.morans_i",
            "apache_24.morans_i",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_morans_i_apache.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "mortality.nmi",
            "mortality_6.nmi",
            "mortality_12.nmi",
            "mortality_24.nmi",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_mortality.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "discharge.nmi",
            "discharge_6.nmi",
            "discharge_12.nmi",
            "discharge_24.nmi",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "Discharge",
            "Discharge (6h)",
            "Discharge (12h)",
            "Discharge (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_discharge.pdf")

    metrics = get_experiment_by_path(
        experiments_dir / experiments[main_experiment],
        json_name,
        [
            "apache.nmi",
            "apache_6.nmi",
            "apache_12.nmi",
            "apache_24.nmi",
        ],
    )[0]

    metric_comparison(
        metrics,
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trend_nmi_apache.pdf")


def compare_prediction_improvement(
    experiments_dir: Path,
    baseline_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
):
    """Compare Prediction Performance"""

    json_name = "ft/classification_scores"

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "roc.mortality",
                "roc.mortality_6",
                "roc.mortality_12",
                "roc.mortality_24",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "improv_roc.pdf")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "prc.mortality",
                "prc.mortality_6",
                "prc.mortality_12",
                "prc.mortality_24",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "improv_prc.pdf")

    json_name = "ft/prediction"

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "mse.apache",
                "mse.apache_6",
                "mse.apache_12",
                "mse.apache_24",
                "mse.risk",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
            "Risk Score",
        ],
        title=None,
    )
    savefig(save_dir / "improv_prediction.pdf")


def compare_prediction(
    experiments_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
):
    """Compare Prediction Performance"""

    json_name = "ft/classification_scores"

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "roc.mortality",
                "roc.mortality_6",
                "roc.mortality_12",
                "roc.mortality_24",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "roc.pdf")

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "prc.mortality",
                "prc.mortality_6",
                "prc.mortality_12",
                "prc.mortality_24",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Mortality",
            "Mortality (6h)",
            "Mortality (12h)",
            "Mortality (24h)",
        ],
        title=None,
    )
    savefig(save_dir / "prc.pdf")

    json_name = "ft/prediction"

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "mse.apache",
                "mse.apache_6",
                "mse.apache_12",
                "mse.apache_24",
                "mse.risk",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "APACHE",
            "APACHE (6h)",
            "APACHE (12h)",
            "APACHE (24h)",
            "Risk Score",
        ],
        title=None,
    )
    savefig(save_dir / "prediction.pdf")


def compare_vae_improvement(
    experiments_dir: Path,
    baseline_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
    subpath: str | None = None,
):
    """Compare VAE metrics"""

    json_name = f"{subpath}/trajectory" if subpath else "trajectory"
    prefix = "improv_" + (f"{subpath}_" if subpath else "")

    metrics = [
        get_experiment_improvement_by_path(
            experiments_dir / dir,
            baseline_dir / dir,
            json_name,
            [
                "smoothness",
                "jerk",
            ],
        )
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()),
        metric_names=[
            "Smoothness",
            "Jerk",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trajectory.pdf")


def compare_vae(
    experiments_dir: Path,
    experiments: dict[str, str],
    save_dir: Path,
    subpath: str | None = None,
):
    """Compare VAE metrics"""

    json_name = f"{subpath}/trajectory" if subpath else "trajectory"
    prefix = f"{subpath}_" if subpath else ""

    metrics = [
        get_experiment_by_path(
            experiments_dir / dir,
            json_name,
            [
                "smoothness",
                "jerk",
            ],
        )[0]
        for dir in experiments.values()
    ]

    metric_comparison(
        *metrics,
        names=list(experiments.keys()) if subpath is not None else None,
        metric_names=[
            "Smoothness",
            "Jerk",
        ],
        title=None,
    )
    savefig(save_dir / f"{prefix}trajectory.pdf")


def main():
    """
    Compare multiple batched DSOM experiments
    """

    parser = ArgumentParser(
        description="Compare multiple batched DSOM experiments based on their benchmarks"
    )

    parser.add_argument(
        "dir",
        type=Path,
        help="Directory containing the experiments (each subdirectory should be one variant and should contain subdirectories with benchmarks for each run)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory for the plots (if none is provided the input directory will be used as a base)",
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        help="Directory of baseline experiment to compare against",
    )

    parser.add_argument(
        "--main",
        default="fcnn",
        help="Name of the main model (directory name or label name if given). This model will be used to show trajectories over connected labels and similar",
    )

    parser.add_argument(
        "--labels",
        help="JSON map between directory name and plot labels for the corresponding experiment (if this is set only experiments in this map are considered)",
    )

    args = parser.parse_args()

    experiments_dir: Path = args.dir
    baseline_dir: Path | None = args.baseline
    save_dir: Path = args.out or args.dir

    if not save_dir.exists():
        save_dir.mkdir()

    labels_map = json.loads(args.labels) if args.labels else None

    set_font_sizes(12, 22, 16)

    experiments = (
        {name: dir for dir, name in labels_map.items()}
        if labels_map
        else {
            dir.name: dir.name for dir in experiments_dir.iterdir() if not dir.is_file()
        }
    )

    compare_som(experiments_dir, experiments, save_dir, args.main)
    compare_som(experiments_dir, experiments, save_dir, args.main, subpath="ft")

    compare_prediction(
        experiments_dir,
        experiments,
        save_dir,
    )

    compare_vae(
        experiments_dir,
        experiments,
        save_dir,
    )
    compare_vae(experiments_dir, experiments, save_dir, subpath="ft")

    if baseline_dir:
        compare_som_improvement(
            experiments_dir, baseline_dir, experiments, save_dir, args.main
        )
        compare_som_improvement(
            experiments_dir,
            baseline_dir,
            experiments,
            save_dir,
            args.main,
            subpath="ft",
        )

        compare_prediction_improvement(
            experiments_dir, baseline_dir, experiments, save_dir
        )

        compare_vae_improvement(experiments_dir, baseline_dir, experiments, save_dir)
        compare_vae_improvement(
            experiments_dir,
            baseline_dir,
            experiments,
            save_dir,
            subpath="ft",
        )
