"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world
(fewer checkpointed layers, then matmul and attention outputs the rest keep), apply it from the next step, and record
it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.models.attention.fa4_forward_op import patch_fa4_forward_op
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_selective_recompute,
    candidate_policies,
    checkpointed_layer_count,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_policy,
    resolve_selective_recompute,
)
from halo.models.introspection.loops import is_looped
from halo.models.selective_recompute import MatmulCost, RecomputeMeter, wrap_checkpoint_functions
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._restore_checkpoints = wrap_checkpoint_functions(plan_layers(model), self._measure)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        self._restore_checkpoints()
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def matmul_costs_across_ranks(local: tuple[MatmulCost, ...]) -> tuple[MatmulCost, ...]:
    """COLLECTIVE: raise on every rank when the ranks measured different matmul classes; each class's seconds and bytes
    take the world MAX, so the slowest rank prices the time saved and the largest the memory, but a class any rank
    priced at no time (none of its calls recomputed, or its output written unseen) stays at no time everywhere."""
    reject_divergent_settings(
        {"matmul_classes": [list(cost.key) for cost in local]},
        "The checkpointing plan's measured matmul classes",
        f"{PLAN_OFF_REMEDY}, or set HALO_SELECTIVE_RECOMPUTE=0.",
    )
    if not local:
        return ()
    n = len(local)
    reduced = rank_max(
        [round(cost.seconds * 1e9) for cost in local]
        + [cost.nbytes for cost in local]
        + [int(cost.seconds == 0) for cost in local]
    )
    return tuple(
        MatmulCost(cost.key, 0.0 if vetoed else ns / 1e9, size)
        for cost, ns, size, vetoed in zip(local, reduced[:n], reduced[n : 2 * n], reduced[2 * n :], strict=True)
    )


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more and keeps no matmul "
                f"or attention outputs: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run: ``packed_rows`` when every micro-batch carries batch × max_length tokens (packed
    rows, or rows that all fill max_length), ``multimodal_rows`` when the collator builds image rows."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        selective_recompute=env_flag("HALO_SELECTIVE_RECOMPUTE", True) and parallelism_config.tp_size == 1,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``; with ``selective_recompute``, price the next step's recompute
    matmuls and spend the budget left on outputs the checkpointed layers keep. The record is written unfinished and
    train end marks it finished, so the next run knows whether this one survived its plan. Not ``required``
    (``when_plannable``), a measured step in which no layer recomputed keeps full checkpointing on every rank
    instead of raising."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
        required: bool = True,
    ):
        self.context = context
        self.required = required
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        # A floored restart drops kept outputs with the step it tightens, as its last plan may have run out of memory.
        self._selective = context.selective_recompute and floor_index == 0
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._meter: RecomputeMeter | None = None
        self._spare_bytes = 0

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)
        elif self._selective and self.plan is not None and self._steps_begun == MEASURE_STEP + 1:
            self._meter = self._matmul_meter(args, model)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._meter is not None:
            self._keep_matmul_outputs(args, state, model)
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        if not self.required and rank_max([int(reading is None)])[0]:
            if is_global_main_process():
                logger.info(
                    "gradient_checkpointing_plan: when_plannable keeps full checkpointing: no checkpointed layer "
                    "recomputed in the measured step."
                )
            return
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self._spare_bytes = budget - predicted
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))

    def _matmul_meter(self, args, model) -> RecomputeMeter | None:
        """Step 3's meter of the checkpointed layers' matmul and attention ops, or None with the reason at INFO on rank
        0. Every input is the same on every rank, so every rank meters or none does."""
        checkpointed = [layer for layer in plan_layers(model) if layer.gradient_checkpointing]
        # Selective contexts need a non-reentrant checkpoint, which the trainer replaces with a reentrant one under EP,
        # CP and routed experts after this callback is built, so the kwargs it enabled checkpointing with decide; with
        # none, transformers enables a non-reentrant one.
        gc_kwargs = args.gradient_checkpointing_kwargs
        if not checkpointed:
            reason = "the plan checkpoints no layer"
        elif self._spare_bytes <= 0:
            reason = "the plan leaves no memory under the budget"
        elif not (gc_kwargs is None or gc_kwargs.get("use_reentrant") is False):
            reason = (
                "the checkpoint is reentrant (as configured, or forced by EP, CP and routed experts), which takes no "
                "selective context"
            )
        else:
            # Else FA4's forward is no dispatcher op, and the meter could neither price nor keep its outputs.
            patch_fa4_forward_op()
            # Early stop is back on, so the meter prices only the ops a recompute runs.
            return RecomputeMeter(checkpointed)
        if is_global_main_process():
            logger.info(f"HALO_SELECTIVE_RECOMPUTE keeps no outputs: {reason}.")
        return None

    def _keep_matmul_outputs(self, args, state, model) -> None:
        """COLLECTIVE: the outputs the checkpointed layers keep from the next step on, within the budget the plan
        left, and the record that names them."""
        costs, self._meter = self._meter.close(), None
        # shortcut: kept outputs fill only what the every_n_layers choice leaves; a joint choice beats it where keeping
        # outputs saves more time per byte than an unchecked layer does, so upgrade when a row's reading shows that.
        world_costs = matmul_costs_across_ranks(costs)
        selective = resolve_selective_recompute(
            world_costs,
            checkpointed_layer_count(self.context.num_layers, self.plan.every_n_layers),
            self._spare_bytes,
        )
        idle = [cost.key for cost in world_costs if cost.seconds == 0]
        if selective is not None:
            self.plan = replace(self.plan, selective_layers=selective.layers, selective_matmuls=selective.matmuls)
            agree_plan(self.plan)
            apply_selective_recompute(model, selective)
            save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Checkpointing plan at step {state.global_step}: "
                + (
                    f"{selective.layers} checkpointed layers keep {len(selective.matmuls)} matmul and attention "
                    "classes' outputs "
                    f"({selective.nbytes / gib:.2f} GiB for {selective.seconds * 1e3:.0f} ms less recompute per "
                    "micro-step)"
                    if selective is not None
                    else "no outputs kept"
                )
                + f" in the {self._spare_bytes / gib:.2f} GiB the budget leaves"
                + (
                    f"; never kept, as keeping them saves no recompute time (past a layer's last saved tensor, or "
                    f"written in place where autograd does not see it): {idle}."
                    if idle
                    else "."
                )
            )


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    required: bool = True,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ.
    Not ``required`` (``when_plannable``), a run something refuses gets ``None`` instead, on every rank alike since the
    refusal facts are rank-uniform, and the reasons at INFO."""
    if not torch.cuda.is_available():
        if not required:
            return None
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    # EP routing moves the hot rank's receive count between steps, and no measured run covers a CP or TP plan:
    # only auto plans them.
    layout = parallelism_config.has_ep_group or parallelism_config.is_cp_mode or parallelism_config.is_tp_mode
    unplanned_layout = ["expert, context or tensor parallelism plans only under an explicit auto"] if layout else []
    if not required and (reasons := refusal_reasons(context) + unplanned_layout):
        # A run with checkpointing off (every non-SFT default) has nothing to plan, so nothing to report.
        if is_global_main_process() and context.gradient_checkpointing:
            logger.info(
                "gradient_checkpointing_plan: when_plannable keeps the configured checkpointing: %s.",
                "; ".join(reasons),
            )
        return None
    reject_unplannable_run(context)
    if parallelism_config.is_tp_mode and env_flag("HALO_SELECTIVE_RECOMPUTE", True) and is_global_main_process():
        logger.info(
            "HALO_SELECTIVE_RECOMPUTE keeps no outputs: under TP a matmul's output is a DTensor the meter "
            "would price at its global size."
        )
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    # shortcut: a world of mixed GPU models raises here under when_plannable too; decline instead when such
    # clusters run the default.
    # The knob decides who joins step 3's reduction, so a rank that differs fails here and not in a hang there.
    reject_divergent_settings(
        {**fingerprint, "selective_recompute": context.selective_recompute},
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster, and "
        "HALO_SELECTIVE_RECOMPUTE alike on every rank.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(
        context, total_device_bytes=total_device_bytes, floor_index=floor_index, required=required
    )
