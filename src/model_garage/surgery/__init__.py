"""
Surgery harness: edit a part of a model and measure it with every arm it needs.

A surgery experiment is only worth reading when it has a baseline, a sham control, an
identity check and a read-back that the edit was really applied. This package runs all
of them the same way for every part and every operation. One call is one run:
replicating it on independent items or on another pair of models is for the
experimenter to add::

    from model_garage.surgery import Experiment, LogProbTask, PartRef, SwapEdit, location_shams

    refs = [PartRef.head(layer=3, head=5)]
    treatment = SwapEdit(donor, refs, donor_name="fine-tune")
    shams = location_shams(donor, target, refs, n=20, seed=0)

    result = Experiment(
        target, LogProbTask(tokenizer, items),
        name="head-swap-L3H5", part="attention_head", operation="swap",
    ).run(treatment, shams=shams, folds=3, recompile=True)

    print(result.summary())
    result.save("results/head_swap_L3H5.json")

Check a model the harness has not seen before with
``python -m model_garage.surgery.selfcheck <model>``.
"""

from model_garage.surgery.checks import (
    Probe,
    changed_params,
    checksum,
    make_probe,
    recompile_check,
    run_probe,
    state_checksums,
    weights_digest,
)
from model_garage.surgery.edits import (
    AblateEdit,
    Edit,
    EditError,
    ExchangeEdit,
    IdentityEdit,
    NoiseEdit,
    ReadBack,
    Receipt,
    ScaleEdit,
    ShapeMismatch,
    SwapEdit,
    WeightEdit,
)
from model_garage.surgery.experiment import (
    ArmResult,
    Experiment,
    ExperimentResult,
    Session,
    SurgeryIntegrityError,
)
from model_garage.surgery.layout import (
    AttentionGeometry,
    ModelLayout,
    UnsupportedArchitecture,
    detect_layout,
)
from model_garage.surgery.parts import (
    ParamSlice,
    Part,
    PartRef,
    attention_layers,
    heads,
    kv_groups,
    mlp_blocks,
    neurons,
    param_table,
    resolve,
    resolve_all,
    whole_layers,
)
from model_garage.surgery.selfcheck import run_selfcheck
from model_garage.surgery.shams import location_shams, noise_shams, random_refs_like
from model_garage.surgery.tasks import CallableTask, ChoiceTask, LogProbTask, Task

__all__ = [
    "AblateEdit",
    "ArmResult",
    "AttentionGeometry",
    "CallableTask",
    "ChoiceTask",
    "Edit",
    "EditError",
    "ExchangeEdit",
    "Experiment",
    "ExperimentResult",
    "IdentityEdit",
    "LogProbTask",
    "ModelLayout",
    "NoiseEdit",
    "ParamSlice",
    "Part",
    "PartRef",
    "Probe",
    "ReadBack",
    "Receipt",
    "ScaleEdit",
    "Session",
    "ShapeMismatch",
    "SurgeryIntegrityError",
    "SwapEdit",
    "Task",
    "UnsupportedArchitecture",
    "WeightEdit",
    "attention_layers",
    "changed_params",
    "checksum",
    "detect_layout",
    "heads",
    "kv_groups",
    "location_shams",
    "make_probe",
    "mlp_blocks",
    "neurons",
    "noise_shams",
    "param_table",
    "random_refs_like",
    "recompile_check",
    "resolve",
    "resolve_all",
    "run_probe",
    "run_selfcheck",
    "state_checksums",
    "weights_digest",
    "whole_layers",
]
