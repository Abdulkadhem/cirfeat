import pytest
import torch

from cirfeat.models import CIRFeatModel, load_cirfeat_checkpoint


@pytest.mark.parametrize("variant", ["frequency_gated", "frequency_gated_multiscale"])
@torch.no_grad()
def test_zero_initialized_residual_is_exact_xfeat_identity(variant: str) -> None:
    model = CIRFeatModel(variant, residual_init=0.0).eval()
    image = torch.rand(1, 3, 128, 160)
    adapted_features, keypoints, reliability = model(image)
    base_features, base_keypoints, base_reliability = model.backbone(image)
    assert torch.equal(adapted_features, base_features)
    assert torch.equal(keypoints, base_keypoints)
    assert torch.equal(reliability, base_reliability)


def test_only_adapter_and_scale_are_trainable() -> None:
    model = CIRFeatModel("frequency_gated")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable
    assert all(name.startswith("adapter.") or name == "residual_scale" for name in trainable)
    assert model.trainable_parameter_count() < 500_000


def test_zero_identity_still_has_gradient_path() -> None:
    model = CIRFeatModel("frequency_gated", residual_init=0.0).train()
    image = torch.rand(1, 3, 64, 64)
    features, _, _ = model(image)
    features.square().mean().backward()
    assert model.residual_scale.grad is not None
    assert model.residual_scale.grad.abs().item() > 0


def test_checkpoint_loader_infers_adapter_width(tmp_path) -> None:
    model = CIRFeatModel("frequency_gated", adapter_width=64)
    payload = model.checkpoint_payload(
        metadata={"config": {"model": {"adapter_width": 64}}}
    )
    checkpoint = tmp_path / "width64.pt"
    torch.save(payload, checkpoint)
    loaded = load_cirfeat_checkpoint(checkpoint)
    assert loaded.adapter.encoder[0].out_channels == 64


@torch.no_grad()
def test_adaptive_calibration_initializes_to_quarter_scale() -> None:
    model = CIRFeatModel("frequency_gated_adaptive", residual_init=0.5).eval()
    output = model.forward_with_aux(torch.rand(2, 3, 64, 64))
    assert output["adaptive_scale"].shape == (2, 1, 1, 1)
    assert torch.allclose(
        output["adaptive_scale"],
        torch.full_like(output["adaptive_scale"], 0.25),
    )


def test_adaptive_checkpoint_roundtrip(tmp_path) -> None:
    model = CIRFeatModel("frequency_gated_adaptive")
    checkpoint = tmp_path / "adaptive.pt"
    torch.save(model.checkpoint_payload(), checkpoint)
    loaded = load_cirfeat_checkpoint(checkpoint)
    assert loaded.calibration_head is not None
    assert loaded.variant == "frequency_gated_adaptive"
