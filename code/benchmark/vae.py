from argparse import ArgumentParser
from pathlib import Path

from numpy.random import RandomState
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import random_split

from ..training import torch_deterministic, VaeTrainingConfig
from ..data import eICUDataset
from ..const import PLOT_DIR, DATA_DIR
from ..models import ProbVAE
from ..plot import (
    reconstruction_error,
    feature_reconstruction_error,
    reconstruction_sequence,
    reconstruction_sequences_grid,
    latent_space_pca,
    latent_space_tsne,
    latent_space,
    savefig,
    set_font_sizes,
)
from .util import savemetrics, pick_patient_groups


def display_vae(
    save_dir: Path,
    model: ProbVAE,
    train_input: torch.Tensor,
    train_input_static: torch.Tensor,
    train_labels: torch.Tensor,
    input: torch.Tensor,
    input_static: torch.Tensor,
    labels: torch.Tensor,
    rng: RandomState = RandomState(),
    input_columns: list[str] | None = None,
):
    """Display different VAE metrics"""

    set_font_sizes(12, 22, 18)

    ## Reconstruction Error
    z_dist = model.encode(input, input_static)
    z = z_dist.mean
    x_hat = model.decode(z, input_static).mean

    mean_predictor = train_input.mean(dim=0).mean(dim=0).cpu().numpy()
    mean_reconstruction_error, median_reconstruction_error = reconstruction_error(
        input.flatten(0, 1).cpu().numpy(),
        x_hat.flatten(0, 1).cpu().numpy(),
        mean_predictor,
    )
    savefig(save_dir / "reconstruction_error.pdf")

    feature_mean_reconstruction_error, feature_median_reconstruction_error = (
        feature_reconstruction_error(
            input.flatten(0, 1).cpu().numpy(),
            x_hat.flatten(0, 1).cpu().numpy(),
        )
    )
    savefig(save_dir / "feature_reconstruction_error.pdf")

    savemetrics(
        save_dir / "reconstruction.json",
        {
            "error": {
                "mean": mean_reconstruction_error,
                "median": median_reconstruction_error,
            },
            "feature_error": {
                "mean": feature_mean_reconstruction_error,
                "median": feature_median_reconstruction_error,
            },
        },
    )

    ## Latent Space
    mortality_rate = labels[:, -24:, :4].flatten(0, 1).cpu().numpy().sum(axis=1)
    apache_score = labels[:, -24:, 8].flatten(0, 1).cpu().numpy()
    z_flat = z[:, -24:, :].flatten(0, 1).cpu()

    mortality_clim = np.min(mortality_rate), np.max(mortality_rate)
    apache_clim = np.min(apache_score), np.max(apache_score)

    pca_embeddings, pca, pca_limits = latent_space_pca(
        z_flat.numpy(), mortality_rate, components=2, title=None
    )
    savefig(save_dir / "latent_space_pca.pdf")
    plt.clf()

    latent_space(
        pca_embeddings,
        apache_score,
        title=None,  # "PCA Latent Space Representation (APACHE)"
    )
    savefig(save_dir / "latent_space_pca_apache.pdf")
    plt.clf()

    # tsne_embeddings, tsne = latent_space_tsne(z_flat.numpy(), mortality_rate)
    # savefig(save_dir / "latent_space_tsne.pdf")
    # plt.clf()
    #
    # latent_space(
    #     tsne_embeddings,
    #     apache_score,
    #     title="t-SNE Latents Space Representation (APACHE)",
    # )
    # savefig(save_dir / "latent_space_tsne_apache.pdf")
    # plt.clf()

    # Display VAE preformance for randomly drawn patient
    mortality_rate = labels[:, -1, 0].cpu().numpy()
    patients, patients_expired = pick_patient_groups(3, list(mortality_rate), rng)
    print(f"Picked Patients:           {patients}")
    print(f"Picked Patients (Expired): {patients_expired}")

    for postfix, patient_group in zip([None, "Expired"], [patients, patients_expired]):
        # pat_title = f"- {postfix}" if postfix else ""
        pat_postfix = f"_{postfix.lower()}" if postfix else ""

        show_features = 5
        reconstruction_sequences_grid(
            input.cpu().numpy()[patient_group, :, :show_features],
            x_hat.cpu().numpy()[patient_group, :, :show_features],
            names=[f"Patient {idx}" for idx in patient_group],
            feature_names=input_columns[:show_features]
            if input_columns is not None
            else None,
            legend=False,
        )
        savefig(save_dir / f"reconstruction_grid{pat_postfix}.pdf")

        for i, pat in enumerate(patient_group):
            reconstruction_sequence(
                input.cpu().numpy()[pat], x_hat.cpu().numpy()[pat], mean_predictor
            )
            savefig(save_dir / f"reconstructions_{i}{pat_postfix}.pdf")

            mortality_rate = labels[pat, -24:, :4].cpu().numpy().sum(axis=1)
            apache_score = labels[pat, -24:, 8].cpu().numpy()
            pat_z_flat = z[pat, -24:, :].cpu().numpy()
            pat_z_pca = pca.transform(pat_z_flat)

            latent_space(
                pat_z_pca,
                mortality_rate,
                title=None,  # f"PCA Latent Space - {i}{pat_title}",
                connect=True,
                clim=mortality_clim,
                nlim=pca_limits,
            )
            savefig(save_dir / f"latent_space_pca_{i}{pat_postfix}.pdf")

            latent_space(
                pat_z_pca,
                apache_score,
                title=None,  # f"PCA Latent Space - {i}{pat_title} (APACHE)",
                connect=True,
                clim=apache_clim,
                nlim=pca_limits,
            )
            savefig(save_dir / f"latent_space_pca_apache_{i}{pat_postfix}.pdf")

    z_metrics = {
        "z_mean": z.mean().item(),
        "z_std": z.std().item(),
        "kl_div": z_dist.kl_div().mean().item(),
    }
    savemetrics(save_dir / "latent_space.json", z_metrics)


def main():
    """Display Quality/Performance of DPSOM using different metrics"""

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
        "--train-data",
        type=Path,
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "vae",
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
    conf = VaeTrainingConfig.load(config_path)
    conf.save(save_dir / "training_config.json", overwrite=True)

    # Torch configuration
    data_generator = torch_deterministic(conf.random_seed)
    rng = np.random.RandomState(
        args.seed or conf.random_seed % (2**32)
    )  # limit seed to np maximum

    print("Loading Data...")
    data = eICUDataset(args.train_data)
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )
    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(args.device)
    train_input_static = data._static[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    test_data = eICUDataset(args.data)
    input = test_data._timeseries.to(args.device)
    input_static = test_data._static.to(args.device)
    labels = test_data._labels.to(args.device)

    print("Loading Model...")
    model = ProbVAE.load(args.model, args.device)[0].eval().to(args.device)

    with torch.no_grad():
        display_vae(
            save_dir,
            model,
            train_input,
            train_input_static,
            train_labels,
            input,
            input_static,
            labels,
            rng,
            input_columns=test_data.timeseries_columns,
        )


if __name__ == "__main__":
    main()
