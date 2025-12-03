from argparse import ArgumentParser
from pathlib import Path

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
    reconstruction_sequence,
    latent_space_pca,
    latent_space_tsne,
    latent_space,
    savefig,
)
from .util import savemetrics


def display_vae(
    save_dir: Path,
    model: ProbVAE,
    train_input: torch.Tensor,
    train_input_static: torch.Tensor,
    train_labels: torch.Tensor,
    val_input: torch.Tensor,
    val_input_static: torch.Tensor,
    val_labels: torch.Tensor,
    time_sequence_len: int = 72,
):
    """Display different VAE metrics"""

    ## Reconstruction Error

    z = model.encode(val_input, val_input_static).mean
    x_hat = model.decode(z).mean

    train_mean = train_input.mean(dim=0).mean(dim=0).cpu().numpy()
    reconstruction_error(
        val_input.flatten(0, 1).cpu().numpy(),
        x_hat.flatten(0, 1).cpu().numpy(),
        train_mean,
    )
    savefig(save_dir / "reconstruction_error.pdf")
    plt.clf()

    ## Latent Space
    mortality_rate = val_labels[:, -24:, :4].flatten(0, 1).cpu().numpy().sum(axis=1)
    apache_score = val_labels[:, -24:, 8].flatten(0, 1).cpu().numpy()
    z_flat = z[:, -24:, :].flatten(0, 1).cpu()

    mortality_clim = np.min(mortality_rate), np.max(mortality_rate)
    apache_clim = np.min(apache_score), np.max(apache_score)

    pca_embeddings, pca = latent_space_pca(z_flat.numpy(), mortality_rate)
    pca_xlim, pca_ylim = plt.xlim(), plt.ylim()
    savefig(save_dir / "latent_space_pca.pdf")
    plt.clf()

    latent_space(
        pca_embeddings, apache_score, title="PCA Latent Space Representation (APACHE)"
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
    for i in range(3):
        # Choose a random row from input and x_hat for reconstruction plot
        idx = np.random.randint(0, val_input.shape[0])

        reconstruction_sequence(
            val_input.cpu().numpy()[idx], x_hat.cpu().numpy()[idx], train_mean
        )
        savefig(save_dir / f"reconstructions_{i}.pdf")
        plt.clf()

        mortality_rate = val_labels[idx, -24:, :4].cpu().numpy().sum(axis=1)
        apache_score = val_labels[idx, -24:, 8].cpu().numpy()
        pat_z_flat = z[idx, -24:, :].cpu().numpy()
        pat_z_pca = pca.transform(pat_z_flat)

        latent_space(
            pat_z_pca, mortality_rate, title=f"PCA Latent Space - {i}", connect=True
        )
        plt.xlim(pca_xlim)
        plt.ylim(pca_ylim)
        plt.clim(*mortality_clim)
        savefig(save_dir / f"latent_space_pca_{i}.pdf")
        plt.clf()

        latent_space(
            pat_z_pca,
            apache_score,
            title=f"PCA Latent Space - {i} (APACHE)",
            connect=True,
        )
        plt.xlim(pca_xlim)
        plt.ylim(pca_ylim)
        plt.clim(*apache_clim)
        savefig(save_dir / f"latent_space_pca_apache_{i}.pdf")
        plt.clf()

    z_metrics = {
        "z_mean": z.mean().item(),
        "z_std": z.std().item(),
        "z_mean_per_dim": z_flat.mean(dim=0).tolist(),
        "z_std_per_dim": z_flat.std(dim=0).tolist(),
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
        default=DATA_DIR / "eicu" / "processed" / "data.h5",
        help="Path to the test data.",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=PLOT_DIR / "benchmarks" / "vae",
        help="Path to the plots directory (Plots will be added to a subdirectory called <name>",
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

    print("Loading Data...")
    # Workaround to get the same train/val data as in training
    data = eICUDataset(Path(args.data))
    train_subset, val_subset = random_split(
        data, lengths=[conf.train_split, 1 - conf.train_split], generator=data_generator
    )

    train_subset = train_subset.indices
    val_subset = val_subset.indices

    train_input = data._timeseries[train_subset].to(args.device)
    train_input_static = data._static[train_subset].to(args.device)
    train_labels = data._labels[train_subset].to(args.device)

    val_input = data._timeseries[val_subset].to(args.device)
    val_input_static = data._static[val_subset].to(args.device)
    val_labels = data._labels[val_subset].to(args.device)

    print("Loading Model...")
    model = ProbVAE.load(args.model, args.device)[0].eval().to(args.device)

    with torch.no_grad():
        display_vae(
            save_dir,
            model,
            train_input,
            train_input_static,
            train_labels,
            val_input,
            val_input_static,
            val_labels,
        )


if __name__ == "__main__":
    main()
