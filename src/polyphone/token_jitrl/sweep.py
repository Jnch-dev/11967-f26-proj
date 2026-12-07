"""Hyperparameter and ablation grid-search runner and Markdown table formatter."""
import json
import time

from polyphone.jitrl import _compute_bucket_q_cache, _count_stats, _metric_key
from polyphone.retrieval import FrozenEncoder
from polyphone.scoring import candidate_coverage, error_audit, scores
from polyphone.token_jitrl.config import TokenJitRLConfigFile, TokenJitRLSweepConfigFile
from polyphone.token_jitrl.io import prepare_token_shared_inputs, write_token_run_outputs
from polyphone.token_jitrl.runner import evaluate_offline_token_setting


def format_token_sweep_table(sweep_summary: dict) -> str:
    """Format a compact Markdown table summarizing best-per-arm token-level JitRL sweep results."""
    lines = [
        "| Arm | Mode | Backup | B | tau | beta | eps | Overall | Hard | Non-majority | Text-disjoint |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    best_by_arm = sweep_summary["best_by_arm"]
    preferred_order = (
        "beta_zero_greedy",
        "beta_zero_beam",
        "memory_only_uniform",
        "memory_only_similarity",
        "token_jitrl_uniform",
        "tone_only_similarity",
        "token_jitrl_greedy_sum",
        "token_jitrl_greedy_max",
        "token_jitrl_beam_max",
        "token_jitrl_beam_sum",
    )
    ordered_arms = [arm for arm in preferred_order if arm in best_by_arm] + [
        arm for arm in sorted(best_by_arm) if arm not in preferred_order
    ]

    def _fmt_acc(slice_dict):
        acc = slice_dict["accuracy"]
        return "—" if acc is None else f"{100.0 * acc:.2f}%"

    for arm in ordered_arms:
        entry = best_by_arm[arm]
        tau_str = "—" if entry["temperature"] is None else f"{entry['temperature']:g}"
        beta_str = "—" if entry["beta"] is None else f"{entry['beta']:g}"
        eps_str = f"{entry['epsilon']:g}"
        sc = entry["scores"]
        lines.append(
            f"| {arm} | {entry['mode']} | {entry['q_backup']} | {entry['beam_size']} | "
            f"{tau_str} | {beta_str} | {eps_str} | "
            f"{_fmt_acc(sc['overall'])} | {_fmt_acc(sc['hard'])} | "
            f"{_fmt_acc(sc['non_majority'])} | {_fmt_acc(sc['text_disjoint'])} |"
        )
    return "\n".join(lines)


def run_token_jitrl_sweep(config: TokenJitRLSweepConfigFile, *, encoder_cls=FrozenEncoder):
    """Sweep token-level JitRL hyperparameters, backups (max vs sum), beam sizes, and controls."""
    shared = prepare_token_shared_inputs(
        split=config.split,
        pilot_dir=config.pilot_dir,
        train_dir=config.train_dir,
        limit=config.limit,
        cedict_path=config.cedict,
        token_scores_path=config.token_scores,
        tokenizer_path=None,
        need_similarity=True,
        retriever_cache=config.retriever_cache,
        retriever_model=config.retriever_model,
        retriever_revision=config.retriever_revision,
        retriever_pooling=config.retriever_pooling,
        retriever_mark_target=config.retriever_mark_target,
        retriever_query_instruction=config.retriever_query_instruction,
        retriever_batch_size=config.retriever_batch_size,
        encoder_cls=encoder_cls,
    )

    sweep_t0 = time.perf_counter()
    results = []

    def _record_entry(arm, mode, weighting, temperature, beta, q_backup, epsilon, beam_size, q_list, w_list):
        recs, elapsed = evaluate_offline_token_setting(
            shared["rows"],
            shared["candidates_list"],
            shared["tries"],
            shared["buckets"],
            q_list,
            w_list,
            hard=shared["hard"],
            majority=shared["majority"],
            train_sentences=shared["train_index"].sentences,
            dictionary=shared["dictionary"],
            base_records=shared["base_records"],
            mode=mode,
            beta=beta,
            q_backup=q_backup,
            epsilon=epsilon,
            beam_size=beam_size,
            log_top_neighbors=0,
            build_full_records=False,
        )
        entry = dict(
            arm=arm,
            mode=mode,
            weighting=weighting,
            temperature=temperature,
            beta=beta,
            q_backup=q_backup,
            epsilon=epsilon,
            beam_size=beam_size,
            scores=scores(recs, "prediction"),
            error_audit=error_audit(recs, "prediction"),
            eval_seconds=elapsed,
        )
        results.append(entry)
        return entry

    uniform_q, uniform_w, uniform_q_seconds = _compute_bucket_q_cache(
        shared["candidates_list"], shared["buckets"], weighting="uniform", temperature=None
    )
    default_eps = float(config.epsilons[0])

    if config.include_beta_zero_controls:
        _record_entry("beta_zero_greedy", "jitrl", "uniform", None, 0.0, "max", 0.0, 1, uniform_q, uniform_w)
        max_beam = max(config.beam_sizes)
        if max_beam > 1:
            _record_entry(
                "beta_zero_beam", "jitrl", "uniform", None, 0.0, "max", 0.0, max_beam, uniform_q, uniform_w
            )

    if config.include_memory_only_control:
        for backup in config.q_backups:
            arm_name = "memory_only_uniform" if backup == "max" else f"memory_only_uniform_{backup}"
            _record_entry(arm_name, "memory_only", "uniform", None, None, backup, default_eps, 1, uniform_q, uniform_w)

    if config.include_uniform_control:
        for beta in config.betas:
            _record_entry(
                "token_jitrl_uniform", "jitrl", "uniform", None, float(beta), "max", default_eps, 1, uniform_q, uniform_w
            )

    sim_q_cache = {}
    for tau in config.temperatures:
        tau_f = float(tau)
        q_list, w_list, q_sec = _compute_bucket_q_cache(
            shared["candidates_list"], shared["buckets"], weighting="similarity", temperature=tau_f
        )
        sim_q_cache[tau_f] = (q_list, w_list, q_sec)

        if config.include_memory_only_control:
            for backup in config.q_backups:
                arm_name = "memory_only_similarity" if backup == "max" else f"memory_only_similarity_{backup}"
                _record_entry(arm_name, "memory_only", "similarity", tau_f, None, backup, default_eps, 1, q_list, w_list)

        if config.include_tone_only_ablation:
            for eps in config.epsilons:
                for beta in config.betas:
                    _record_entry(
                        "tone_only_similarity",
                        "tone_only",
                        "similarity",
                        tau_f,
                        float(beta),
                        "max",
                        float(eps),
                        1,
                        q_list,
                        w_list,
                    )

        for backup in config.q_backups:
            for beam in config.beam_sizes:
                arm = f"token_jitrl_{'greedy' if beam == 1 else 'beam'}_{backup}"
                for eps in config.epsilons:
                    for beta in config.betas:
                        _record_entry(
                            arm,
                            "jitrl",
                            "similarity",
                            tau_f,
                            float(beta),
                            backup,
                            float(eps),
                            int(beam),
                            q_list,
                            w_list,
                        )

    sweep_seconds = time.perf_counter() - sweep_t0

    best_by_arm = {}
    for entry in results:
        arm = entry["arm"]
        if arm not in best_by_arm or _metric_key(entry, config.select_metric) > _metric_key(
            best_by_arm[arm], config.select_metric
        ):
            best_by_arm[arm] = entry

    config.out_dir.mkdir(parents=True, exist_ok=True)
    (config.out_dir / "run_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    target_arm = config.select_arm if config.select_arm in best_by_arm else next(iter(best_by_arm))
    best_entry = best_by_arm[target_arm]
    best_config_path = None
    best_run_summary = None

    if config.save_best_predictions:
        best_tau = best_entry["temperature"]
        best_beta = best_entry["beta"]
        if best_entry["weighting"] == "similarity":
            q_list, w_list, q_sec = sim_q_cache[float(best_tau)]
        else:
            q_list, w_list, q_sec = uniform_q, uniform_w, uniform_q_seconds

        best_dir = config.out_dir / "best"
        best_single_cfg = TokenJitRLConfigFile(
            out_dir=best_dir,
            split=config.split,
            pilot_dir=config.pilot_dir,
            train_dir=config.train_dir,
            limit=config.limit,
            cedict=config.cedict,
            token_scores=config.token_scores,
            retriever_cache=config.retriever_cache if best_entry["weighting"] == "similarity" else None,
            retriever_model=config.retriever_model if best_entry["weighting"] == "similarity" else None,
            retriever_revision=config.retriever_revision if best_entry["weighting"] == "similarity" else None,
            retriever_pooling=config.retriever_pooling if best_entry["weighting"] == "similarity" else None,
            retriever_mark_target=config.retriever_mark_target if best_entry["weighting"] == "similarity" else None,
            retriever_query_instruction=(
                config.retriever_query_instruction if best_entry["weighting"] == "similarity" else None
            ),
            retriever_batch_size=config.retriever_batch_size,
            mode=best_entry["mode"],
            weighting=best_entry["weighting"],
            temperature=best_tau,
            beta=best_beta,
            q_backup=best_entry["q_backup"],
            epsilon=float(best_entry["epsilon"]),
            beam_size=int(best_entry["beam_size"]),
            log_top_neighbors=config.log_top_neighbors,
        )
        best_records, adjust_sec = evaluate_offline_token_setting(
            shared["rows"],
            shared["candidates_list"],
            shared["tries"],
            shared["buckets"],
            q_list,
            w_list,
            hard=shared["hard"],
            majority=shared["majority"],
            train_sentences=shared["train_index"].sentences,
            dictionary=shared["dictionary"],
            base_records=shared["base_records"],
            mode=best_single_cfg.mode,
            beta=best_single_cfg.beta,
            q_backup=best_single_cfg.q_backup,
            epsilon=best_single_cfg.epsilon,
            beam_size=best_single_cfg.beam_size,
            log_top_neighbors=config.log_top_neighbors,
            build_full_records=True,
        )
        best_run_summary = write_token_run_outputs(
            best_dir,
            config_payload=best_single_cfg.model_dump(mode="json"),
            records=best_records,
            split=config.split,
            mode=best_single_cfg.mode,
            weighting=best_single_cfg.weighting,
            temperature=best_single_cfg.temperature,
            beta=best_single_cfg.beta,
            q_backup=best_single_cfg.q_backup,
            epsilon=best_single_cfg.epsilon,
            beam_size=best_single_cfg.beam_size,
            base_run=shared["base_run"],
            retrieval_info=shared["retrieval_info"],
            q_seconds=q_sec,
            adjust_seconds=adjust_sec,
            buckets=shared["buckets"],
        )
        best_config_path = str(best_dir / "run_config.json")

    bucket_sizes = [b.size for b in shared["buckets"]]
    coverage_records = [
        dict(
            gold=row[3],
            candidates=cands,
            hard=row[2] in shared["hard"],
            majority=shared["majority"].get(row[2]),
            text_disjoint=row[0] not in shared["train_index"].sentences,
        )
        for row, cands in zip(shared["rows"], shared["candidates_list"], strict=True)
    ]
    sweep_summary = dict(
        split=config.split,
        method="token_jitrl",
        select_arm=target_arm,
        select_metric=config.select_metric,
        candidate_inventory="cedict_union_train",
        candidate_coverage=candidate_coverage(coverage_records),
        bucket_sizes={**_count_stats(bucket_sizes), "zero": sum(s == 0 for s in bucket_sizes)},
        base_run=shared["base_run"],
        retrieval=shared["retrieval_info"],
        uniform_q_seconds=uniform_q_seconds,
        sweep_seconds=sweep_seconds,
        num_evaluations=len(results),
        best_by_arm=best_by_arm,
        best_config_path=best_config_path,
        best_run_summary=best_run_summary,
        results=results,
    )
    (config.out_dir / "sweep_summary.json").write_text(
        json.dumps(sweep_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return sweep_summary
