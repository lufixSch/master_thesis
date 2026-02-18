from pathlib import Path
from typing import Any, Self

import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from .distributions import IndependentNormal
from .base import Model, Identity
from .losses import temporal_smoothness_loss
from .encoder_decoder import EncoderDecoder
from .grn import GRN


class VAE(Model):
    """VAE base class to reduce repeating implementations"""

    kl_weight: float

    base: EncoderDecoder

    latent_mean: nn.Module
    latent_logvar: nn.Module

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        ts_weight: float,
        device: str = "cpu",
    ) -> None:
        super(VAE, self).__init__()

        self.base = base

        self._initial_kl_weight = kl_weight
        self.kl_weight = kl_weight
        self._initial_ts_weight = ts_weight
        self.ts_weight = ts_weight
        self.device = device

    @property
    def latent_dim(self):
        return self.base.latent_dim

    @property
    def input_length(self):
        return self.base.input_length

    @property
    def input_channels(self):
        return self.base.input_channels

    @property
    def dropout(self):
        return self.base.dropout

    def _model_latent_distribution(self, h: Tensor) -> IndependentNormal:
        """Models the latent representation of the input from the encoder output

        Args:
            h (torch.Tensor): Encoder output

        Returns:
            IndependentNormal: Latent distribution
        """

        mean, log_var = self.latent_mean(h), self.latent_logvar(h)
        return IndependentNormal(
            mean.view(-1, self.base.input_length, self.base.latent_dim),
            log_var.view(-1, self.base.input_length, self.base.latent_dim),
        )

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Dictionary containing all hyperparameter needed to initialize the model"""

        return {
            "base": self.base.hyperparameters,
            "kl_weight": self._initial_kl_weight,
            "ts_weight": self._initial_ts_weight,
            "model_type": {
                "mode": self.__class__.__name__,
                "base": self.base.__class__.__name__,
            },
        }

    @classmethod
    def load(cls, path: Path, device: str = "cpu", **overwrite) -> tuple[Self, dict]:
        """Load model checkpoint from file

        Args:
            path (Path): Path to the model checkpoint
            device (str): Device to use for the model
            **overwrite: Overwrite VAE model arguments (see model init, don't overwrite arguments affecting the parameter count)

        Returns: Tuple[Self, dict]: A tuple containing:
            - The model instance,
            - The training state for this checkpoint
        """

        assert cls.__name__ != "VAE", "Method can not be called on VAE baseclass!"

        ckp = torch.load(path)
        hyperparameters = {**ckp["hyperparameters"], **overwrite}

        model = cls.from_hyperparameters(**hyperparameters, device=device)
        model.load_state_dict(ckp["state_dict"])

        return model, ckp["training_state"]

    @classmethod
    def from_hyperparameters(
        cls,
        base: dict[str, Any],
        model_type: dict[str, Any],
        device: str = "cpu",
        **kwargs,
    ) -> Self:
        """Initialize VAE just from Hyperparameters

        This will initialize the correct VAE as well as Encoder/Decoder model based on `model_type`

        Raises error if this is called on the `VAE` base class. Error type must be chosen manually
        """

        assert cls.__name__ != "VAE", "Method can not be called on VAE baseclass!"

        base_name = model_type["base"]
        base_class = EncoderDecoder.build(base_name, **base)

        vae_mode = model_type["mode"]

        if cls.__name__ == vae_mode:
            return cls(base_class, **kwargs, device=device)

        for cl in cls.subclasses():
            if cl.__name__ != vae_mode:
                continue

            return cl(base_class, **kwargs, device=device)

        raise ValueError(f"Invalid VAE Class: {vae_mode}")


class MseVAE(VAE):
    """Wrapper class to build a VAE with MSE for reconstruction error from any EncoderDecoder model"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        ts_weight: float,
        device: str = "cpu",
    ) -> None:
        super(MseVAE, self).__init__(base, kl_weight, ts_weight, device)

        self.latent_mean = nn.Linear(base.encoder_out_dim, base.latent_dim)
        self.latent_logvar = nn.Linear(base.encoder_out_dim, base.latent_dim)

        self.x_out_proj = nn.Linear(base.decoder_out_dim, base.input_channels)
        self.s_out_proj = nn.Linear(
            base.decoder_out_dim_static, base.input_channels_static
        )

    def encode(self, x: Tensor) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        h = self.base.encode(x)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor) -> Tensor:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            torch.Tensor: The reconstructed timeseries input:
        """

        h, _ = self.base.decode(z)

        return self.x_out_proj(h).view(
            -1, self.base.input_length, self.base.input_channels
        )

    def forward(self, x: Tensor) -> tuple[Tensor, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Reconstructed timeseries tensor.
                - Reconstructed static tensor (if exists).
                - Latent distribution
                - Sampled latent space tensor.
        """

        z = self.encode(x)
        z_sample = z.sample()

        x_hat, _ = self.decode(z_sample)

        return x_hat, z, z_sample

    def loss(
        self,
        x: Tensor,
        x_hat: Tensor,
        z: IndependentNormal,
        z_sample: Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Input timeseries tensor in original dimensions.
            s (torch.Tensor): Input static tensor.
            x_hat (torch.Tensor): Reconstructed timeseries input tensor.
            s_hat (torch.Tensor): Reconstructed static input tensor (if exists).
            z (IndependentNormal): Latent distribution
            z_sample (torch.Tensor): Sampled latent variable

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal Smoothness loss tensor.
        """

        # Reconstruction loss
        mse_loss = nn.functional.mse_loss(x_hat, x)

        # KL divergence loss
        kl_div = z.kl_div().mean()

        # Temporal smoothness loss
        ts_loss = temporal_smoothness_loss(z_sample, 10)

        return (
            mse_loss + self.kl_weight * kl_div + self.ts_weight * ts_loss,
            mse_loss,
            kl_div,
            ts_loss,
        )


class ProbVAE(VAE):
    """Wrapper class to build VAE with log probability as reconstruction error from any EncoderDecoder model"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        ts_weight: float,
        device: str = "cpu",
    ) -> None:
        super(ProbVAE, self).__init__(base, kl_weight, ts_weight, device)

        self.latent_mean = nn.Linear(base.encoder_out_dim, base.latent_dim)
        self.latent_logvar = nn.Linear(base.encoder_out_dim, base.latent_dim)

        self.decoder_mean = nn.Linear(base.decoder_out_dim, base.input_channels)
        self.decoder_log_var = nn.Linear(base.decoder_out_dim, base.input_channels)

    def encode(self, x: Tensor, *_, **__) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        h = self.base.encode(x)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor, *_, **__) -> IndependentNormal:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            IndependentNormal: reconstruction space distribution
        """

        h, _ = self.base.decode(z)
        return self._model_decoder_distribution(
            h,
            self.decoder_mean,
            self.decoder_log_var,
            [self.base.input_length, self.base.input_channels],
        )

    def _model_decoder_distribution(
        self, h: Tensor, mean_proj: nn.Module, log_var_proj: nn.Module, dims: list[int]
    ) -> IndependentNormal:
        """Models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution from the decoder output

        Args:
            h (torch.Tensor): decoder output

        Returns:
            IndependentNormal: Distribution
        """

        mean, log_var = mean_proj(h), log_var_proj(h)

        # Soft Upper and lower bound for log_var (to prevent just learning arbitrary high variance and getting stuck at 0/+inf)
        # TODO: Make upper bound a hyperparameter
        log_var = (10.0 - softplus(10.0 - log_var)).clamp(min=-1e2)
        # log_var = torch.clamp(log_var, min=-1e2, max=1e2)

        return IndependentNormal(
            mean.view(-1, *dims),
            log_var.view(-1, *dims),
        )

    def forward(
        self, x: Tensor, *_, **__
    ) -> tuple[IndependentNormal, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[IndependentNormal, IndependentNormal, torch.Tensor]: A tuple containing:
                - Distribution modeling the reconstruction space given the latent representation
                - Distribution modeling the latent space given the input
                - Sampled latent space tensor.
        """

        z = self.encode(x)
        z_sample = z.sample()

        x_hat = self.decode(z_sample)

        return x_hat, z, z_sample

    def loss(
        self,
        x: Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: Tensor,
        *_,
        x_mask: Tensor | None = None,
        **__,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable
            x_mask (torch.Tensor): Mask indicating which values where imputated (0) and which not (1)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal Smoothness loss tensor.
        """

        # Reconstruction loss
        log_probs = x_hat.log_prob(x)

        if x_mask is not None:
            log_probs = log_probs * x_mask
            log_lh_loss = -torch.sum(log_probs) / torch.sum(x_mask)
        else:
            log_lh_loss = -torch.mean(log_probs)

        # KL divergence loss
        kl_div = z.kl_div().mean()

        # Temporal smoothness loss
        ts_loss = temporal_smoothness_loss(z_sample, 10)

        return (
            log_lh_loss + self.kl_weight * kl_div + self.ts_weight * ts_loss,
            log_lh_loss,
            kl_div,
            ts_loss,
        )


class MultimodalProbVAE(ProbVAE):
    """Wrapper class to build VAE with log probability as reconstruction error and multimodal input from any EncoderDecoder model"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        ts_weight: float,
        device: str = "cpu",
        **_,
    ) -> None:
        super(MultimodalProbVAE, self).__init__(base, kl_weight, ts_weight, device)

        if base.decoder_out_dim_static:
            self.decoder_mean_static = nn.Linear(
                base.decoder_out_dim_static, base.input_channels_static
            )
            self.decoder_log_var_static = nn.Linear(
                base.decoder_out_dim_static, base.input_channels_static
            )

    def encode(self, x: Tensor, s: Tensor) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        h = self.base.encode(x, s)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor, *_, **__) -> IndependentNormal:
        """Decoder that models the likelihood of different inputs given the latent embedding as a multivariate independant normal distribution.

        Returns:
            IndependentNormal: Timeseries reconstruction space distribution
            IndependentNormal: Static reconstruction space distribution (if exists)
        """

        hx, hs = self.base.decode(z)

        return self._model_decoder_distribution(
            hx,
            self.decoder_mean,
            self.decoder_log_var,
            [self.base.input_length, self.base.input_channels],
        )
        # ), self._model_decoder_distribution(
        #     hs,
        #     self.decoder_mean_static,
        #     self.decoder_log_var_static,
        #     [self.base.input_channels_static],
        # ) if hs is not None else None

    def forward(
        self, x: Tensor, s: Tensor
    ) -> tuple[IndependentNormal, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[IndependentNormal, IndependentNormal, torch.Tensor]: A tuple containing:
                - Distribution modeling the timeseries reconstruction space given the latent representation
                - Distribution modeling the static reconstruction space given the latent representation
                - Distribution modeling the latent space given the input
                - Sampled latent space tensor.
        """

        z = self.encode(x, s)
        z_sample = z.sample()

        x_hat = self.decode(z_sample)

        return x_hat, z, z_sample

    def loss(
        self,
        x: Tensor,
        x_hat: IndependentNormal,
        z: IndependentNormal,
        z_sample: Tensor,
        s: Tensor,
        s_hat: IndependentNormal | None = None,
        x_mask: Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate the ELBO loss for the VAE.

        Args:
            x (torch.Tensor): Timeseries input tensor in original dimensions.
            x_hat (IndependentNormal): Distribution modeling the timeseries reconstruction space given the latent sample
            z (IndependentNormal): Distribution modeling the latent space given the input
            z_sample (torch.Tensor): Sampled latent variable
            s (torch.Tensor): Static input tensor in original dimensions.
            s_hat (IndependentNormal): Distribution modeling the static reconstruction space given the latent sample
            x_mask (torch.Tensor): Mask indicating which values where imputated (0) and which not (1)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - Total ELBO loss tensor.
                - Reconstruction loss tensor.
                - KL divergence loss tensor.
                - Temporal Smoothness loss tensor.
        """

        # Reconstruction loss
        x_log_probs = x_hat.log_prob(x)
        if x_mask is not None:
            x_log_probs = x_log_probs * x_mask
            x_log_lh_loss = -torch.sum(x_log_probs) / torch.sum(x_mask)
        else:
            x_log_lh_loss = -torch.mean(x_log_probs)

        s_log_lh_loss = -torch.mean(s_hat.log_prob(s)) if s_hat is not None else 0
        log_lh_loss = x_log_lh_loss + s_log_lh_loss

        # KL divergence loss
        kl_div = z.kl_div().mean()

        # Temporal smoothness loss
        ts_loss = temporal_smoothness_loss(z_sample, 10)

        return (
            log_lh_loss + self.kl_weight * kl_div + self.ts_weight * ts_loss,
            log_lh_loss,
            kl_div,
            ts_loss,
        )


class ConditionalProbVae(MultimodalProbVAE):
    """Uses static data added to the timeseries data as conditional to model latent space"""

    def __init__(
        self,
        base: EncoderDecoder,
        kl_weight: float,
        ts_weight: float,
        gated: bool = False,
        gate_dropout: float = 0.0,
        device: str = "cpu",
    ) -> None:
        super().__init__(base, kl_weight, ts_weight, device)

        self.gated = gated
        self.gate_dropout = gate_dropout

        self.input_grn = (
            GRN(
                base.input_channels,
                base.input_channels_static,
                dropout=gate_dropout,
                norm="layer",
            )
            if gated
            else Identity()
        )

        self.latent_grn = (
            GRN(
                base.latent_dim,
                base.input_channels_static,
                dropout=gate_dropout,
                norm="layer",
            )
            if gated
            else Identity()
        )

    def encode(self, x: Tensor, s: Tensor) -> IndependentNormal:
        """Encode the input values

        Returns:
            IndependentNormal: Latent distribution
        """

        c = self.base.embedd_cond(s)

        x_gated = self.input_grn(x, s.unsqueeze(1).repeat(1, x.shape[1], 1))

        h = self.base.encode(x_gated, s, c)
        return self._model_latent_distribution(h)

    def decode(self, z: Tensor, s: Tensor | None) -> IndependentNormal:
        c = self.base.embedd_cond(s) if s is not None else None

        # z_gated = self.latent_grn(
        #     z, s.unsqueeze(1).repeat(1, z.shape[1], 1) if s is not None else None
        # )

        hx, hs = self.base.decode(z, c)

        return self._model_decoder_distribution(
            hx,
            self.decoder_mean,
            self.decoder_log_var,
            [self.base.input_length, self.base.input_channels],
        )
        # ), self._model_decoder_distribution(
        #     hs,
        #     self.decoder_mean_static,
        #     self.decoder_log_var_static,
        #     [self.base.input_channels_static],
        # ) if hs is not None else None

    def forward(
        self, x: Tensor, s: Tensor
    ) -> tuple[IndependentNormal, IndependentNormal, Tensor]:
        """Forward pass through the VAE (For training)

        Returns:
            Tuple[IndependentNormal, IndependentNormal, torch.Tensor]: A tuple containing:
                - Distribution modeling the timeseries reconstruction space given the latent representation
                - Distribution modeling the latent space given the input
                - Sampled latent space tensor.
        """

        c = self.base.embedd_cond(s)

        x_gated = self.input_grn(x, s.unsqueeze(1).repeat(1, x.shape[1], 1))

        h = self.base.encode(x_gated, s, c)
        z = self._model_latent_distribution(h)

        z_sample = z.sample()

        # z_gated = self.latent_grn(
        #     z_sample,
        #     s.unsqueeze(1).repeat(1, z_sample.shape[1], 1) if s is not None else None,
        # )
        hx, hs = self.base.decode(z_sample, c)

        x_hat = self._model_decoder_distribution(
            hx,
            self.decoder_mean,
            self.decoder_log_var,
            [self.base.input_length, self.base.input_channels],
        )
        # s_hat = (
        #     self._model_decoder_distribution(
        #         hs,
        #         self.decoder_mean_static,
        #         self.decoder_log_var_static,
        #         [self.base.input_channels_static],
        #     )
        #     if hs is not None
        #     else None,
        # )

        return x_hat, z, z_sample

    @property
    def hyperparameters(self) -> dict[str, Any]:
        hyp = super().hyperparameters
        hyp["gated"] = self.gated
        hyp["gate_dropout"] = self.gate_dropout

        return hyp
