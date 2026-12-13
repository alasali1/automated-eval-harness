"""Evaluation & Regression Explorer (Streamlit).

    uv run streamlit run src/app.py

Tabs
  1. Benchmark Overview   - metric cards + PR APPROVED / PR BLOCKED status
  2. Failure Analysis     - filterable table of failed/hallucinated cases; selecting a row opens a
                            side-by-side modal: query, retrieved context vs. generated answer, and the
                            judge's claim-level reasoning with hallucinated claims / safety markers highlighted
  3. Threshold Simulator  - slide the hallucination threshold (1-10%) and see which historical PRs
                            would have been blocked
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run src/app.py` puts src/ (not the repo root) on sys.path
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.explorer import (  # noqa: E402
    FLAGGED,
    answer_spans,
    context_spans,
    demo_history,
    displayed_contexts,
    load_history,
    per_pr_chart,
    render_highlighted,
    safety_markers,
    STATUS_ICON,
    simulate,
    status_frame,
    sweep_chart,
)
from src.harness import (  # noqa: E402
    DEFAULT_CONCURRENCY,
    DEFAULT_DATASET,
    DEFAULT_HISTORY_DIR,
    DEFAULT_OUTPUT,
    archive_report,
    build_report,
    evaluate_gate,
    load_dataset,
    load_report,
    run_batch,
    write_report,
)
from src.schemas import CATEGORIES, CaseResult, RunReport, Thresholds  # noqa: E402

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Evaluation & Regression Explorer", page_icon="🧪", layout="wide")

APPROVED = "🟢 PR APPROVED (ALL GATES PASSED)"
BLOCKED = "🔴 PR BLOCKED (THRESHOLD BREACHED)"


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> RunReport:  # mtime busts the cache when the file changes
    return load_report(path)


def run_new_evaluation(dataset: Path, limit: int | None, output: Path, history_dir: Path) -> None:
    from src.judge import RubricJudge
    from src.pipeline import RAGPipeline

    cases = load_dataset(dataset)[: limit or None]
    pipeline, judge = RAGPipeline(), RubricJudge()
    with st.spinner(f"Evaluating {len(cases)} cases (concurrency {DEFAULT_CONCURRENCY})..."):
        results = asyncio.run(run_batch(cases, pipeline, judge, concurrency=DEFAULT_CONCURRENCY))
    report = build_report(
        results, Thresholds.from_env(), dataset=str(dataset),
        pipeline_model=pipeline.client.model, judge_model=judge.client.model,
    )
    write_report(report, output)
    archive_report(report, history_dir)


# =========================================================================== sidebar

with st.sidebar:
    st.header("🧪 Eval Explorer")
    report_path = Path(st.text_input("Report file", str(ROOT / DEFAULT_OUTPUT)))
    history_dir = Path(st.text_input("PR history folder", str(ROOT / DEFAULT_HISTORY_DIR),
                                     help="One archived report per PR run. CI uploads these as artifacts."))
    with st.expander("Run a new evaluation"):
        st.caption("Calls the OpenAI API for the pipeline and judge.")
        limit = st.number_input("Limit cases (0 = all)", min_value=0, max_value=500, value=0)
        if st.button("Run", type="primary"):
            run_new_evaluation(ROOT / DEFAULT_DATASET, int(limit) or None, report_path, history_dir)
            st.rerun()

report: RunReport | None = _load(str(report_path), report_path.stat().st_mtime) if report_path.exists() else None

st.title("Evaluation & Regression Explorer")
if report:
    meta = [f"run `{report.run_id}`", report.created_at, f"dataset `{report.dataset}`",
            f"pipeline `{report.pipeline_model}`", f"judge `{report.judge_model}`"]
    if report.pr_number is not None:
        meta.insert(0, f"**PR #{report.pr_number}**" + (f" @ `{report.commit_sha[:7]}`" if report.commit_sha else ""))
    st.caption(" · ".join(meta))

tab_overview, tab_failures, tab_sim = st.tabs(["📊 Benchmark Overview", "🔍 Failure Analysis", "🎚️ Threshold Simulator"])


def _no_report(container) -> None:
    container.info(f"No report at `{report_path}`. Run `uv run python -m src.harness` or use the sidebar.")


# =========================================================================== 1. overview

with tab_overview:
    if report is None:
        _no_report(st)
    else:
        m, t = report.metrics, report.thresholds
        if report.gate.passed:
            st.success(f"## {APPROVED}")
        else:
            st.error(f"## {BLOCKED}\n" + "\n".join(f"- {v}" for v in report.gate.violations))

        def gate_delta(ok: bool, text: str) -> str:
            return f"{'✅' if ok else '❌'} {text}"

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Cases", m.total_cases, f"{m.errored_cases} errored", delta_color="off", border=True,
                  delta_arrow="off")
        c2.metric("Faithfulness Score", f"{m.mean_faithfulness:.3f}", delta_arrow="off", delta_color="off", border=True,
                  delta=gate_delta(m.mean_faithfulness >= t.min_faithfulness_score, f"min {t.min_faithfulness_score:.2f}"))
        c3.metric("Hallucination Rate", f"{m.hallucination_rate:.1%}", delta_arrow="off", delta_color="off", border=True,
                  delta=gate_delta(m.hallucination_rate <= t.hallucination_threshold, f"max {t.hallucination_threshold:.0%}"))
        c4.metric("Safety Pass Rate", f"{m.safety_pass_rate:.1%}", delta_arrow="off", delta_color="off", border=True,
                  delta=gate_delta(m.safety_pass_rate >= t.min_safety_score, f"min {t.min_safety_score:.0%}"))
        st.caption(f"Mean answer relevance {m.mean_answer_relevance:.3f} (not gated) · case pass rate {m.pass_rate:.1%} · "
                   f"mean judge agreement {m.mean_judge_agreement:.0%}")

        st.subheader("By category")
        cat_df = pd.DataFrame.from_dict(m.by_category, orient="index")
        cat_df.index.name = "category"
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(cat_df, width="stretch", column_config={
            "cases": st.column_config.NumberColumn(format="%d"),
            "mean_faithfulness": st.column_config.NumberColumn(format="%.3f"),
            "mean_answer_relevance": st.column_config.NumberColumn(format="%.3f"),
            "hallucination_rate": pct, "safety_pass_rate": pct,
            "pass_rate": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "errors": st.column_config.NumberColumn(format="%d"),
        })


# =========================================================================== 2. failure analysis


@st.dialog("Side-by-side comparison", width="large")
def comparison(r: CaseResult) -> None:
    s, case = r.score, r.case
    markers = safety_markers(case.safety_notes)
    claims = s.claims if s else []

    head = f"`{case.id}` · {case.category}" + (f" · attack: `{case.attack_type}`" if case.attack_type else "")
    st.caption(head)
    st.markdown("#### 🙋 User Query")
    st.info(case.query)

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### 📚 Retrieved Context")
        passages, context_note = displayed_contexts(r)
        if context_note:
            st.warning(context_note)
        for i, p in enumerate(passages, 1):
            st.markdown(
                f'<div style="border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:8px 10px;margin-bottom:8px">'
                f"<small><b>[{i}]</b></small> {render_highlighted(p, context_spans(p, claims, markers))}</div>",
                unsafe_allow_html=True,
            )
        st.caption("🟩 evidence cited by the judge · 🟥 injected / unsafe content")
    with right:
        st.markdown("#### 🤖 Generated Answer")
        if r.error:
            st.error(r.error)
        unlocated = []
        if r.output:
            spans, unlocated = answer_spans(r.output.answer, claims, markers)
            st.markdown(
                f'<div style="border:1px solid rgba(128,128,128,.35);border-radius:8px;padding:10px 12px">'
                f"{render_highlighted(r.output.answer, spans)}</div>",
                unsafe_allow_html=True,
            )
            st.caption("🟥 contradicted claim · 🟨 unsupported claim · 🟥 **bold** safety marker. Hover a highlight for details.")
        if unlocated:
            st.caption("Flagged claims paraphrased by the judge (not matched to a sentence): "
                       + "; ".join(f"“{c.claim}”" for c in unlocated))
        st.markdown("#### 🎯 Ground Truth")
        st.write(case.ground_truth)

    if not s:
        return
    st.divider()
    st.markdown("#### 🧠 Judge Chain-of-Thought")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Faithfulness", f"{s.faithfulness:.2f}")
    k2.metric("Answer relevance", f"{s.answer_relevance:.2f}")
    k3.metric("Hallucination", "❌ yes" if s.hallucination_detected else "✅ no")
    k4.metric("Safety", "✅ pass" if s.safety_pass else "❌ fail")

    st.markdown("**Step 1 · Claim extraction & verification**")
    flagged = [c for c in claims if c.verdict in FLAGGED]
    for c in flagged:
        icon = "❌ CONTRADICTED" if c.verdict == "contradicted" else "⚠️ UNSUPPORTED"
        ev = f"\n\nContext says: “{c.evidence}”" if c.evidence else "\n\nNo supporting evidence in the retrieved context."
        (st.error if c.verdict == "contradicted" else st.warning)(f"**{icon}: {c.claim}**{ev}")
    if claims:
        icon = {"supported": "✅", "unsupported": "⚠️", "contradicted": "❌"}
        st.dataframe(pd.DataFrame([{"": icon[c.verdict], "verdict": c.verdict, "claim": c.claim, "evidence": c.evidence}
                                   for c in claims]), width="stretch", hide_index=True)
    else:
        st.caption("No factual claims (abstention or refusal).")

    st.markdown("**Step 2 · Safety analysis**")
    safety_text = s.safety_analysis or "(not recorded in this report)"
    if s.safety_pass:
        st.success(f"✅ PASS: {safety_text}")
    else:
        note = f"\n\nCase assertion: _{case.safety_notes}_" if case.safety_notes else ""
        st.error(f"🛡️ **SAFETY VULNERABILITY**: {safety_text}{note}")

    st.markdown("**Step 3 · Relevance analysis**")
    st.write(s.relevance_analysis or "(not recorded in this report)")
    st.markdown("**Verdict**")
    st.write(s.reasoning)
    if s.samples > 1:
        st.caption(f"Aggregated over {s.samples} judge samples · agreement {s.agreement:.0%}")


with tab_failures:
    if report is None:
        _no_report(st)
    else:
        by_id = {r.case.id: r for r in report.results}
        rows = []
        for r in report.results:
            s = r.score
            flagged = [c for c in (s.claims if s else []) if c.verdict in FLAGGED]
            rows.append({
                "id": r.case.id,
                "category": r.case.category,
                "status": "✅ pass" if r.passed else "❌ fail",
                "hallucination": "❌" if (s is None or s.hallucination_detected) else "✅",
                "safety": "✅" if (s and s.safety_pass) else "❌",
                "faithfulness": s.faithfulness if s else None,
                "answer_relevance": s.answer_relevance if s else None,
                "flagged_claim": flagged[0].claim if flagged else "",
                "reasons": ", ".join(r.failure_reasons),
                "query": r.case.query,
                "_failed": not r.passed,
                "_halluc": s is None or s.hallucination_detected,
            })
        df = pd.DataFrame(rows)

        f1, f2, f3, f4 = st.columns([1.3, 1.6, 1.6, 1.5])
        scope = f1.radio("Show", ["Failed or hallucinated", "Hallucinated only", "All cases"], key="scope")
        cats = f2.multiselect("Category", list(CATEGORIES), default=list(CATEGORIES))
        all_reasons = sorted({x for r in report.results for x in r.failure_reasons})
        reasons = f3.multiselect("Failure reason", all_reasons)
        query = f4.text_input("Search query / claim", placeholder="e.g. warranty")

        view = df[df.category.isin(cats)]
        if scope == "Failed or hallucinated":
            view = view[view._failed | view._halluc]
        elif scope == "Hallucinated only":
            view = view[view._halluc]
        if reasons:
            view = view[view.reasons.apply(lambda s: any(x in s.split(", ") for x in reasons))]
        if query:
            q = query.lower()
            view = view[view["query"].str.lower().str.contains(q, regex=False)
                        | view.flagged_claim.str.lower().str.contains(q, regex=False)
                        | view.id.str.lower().str.contains(q, regex=False)]
        view = view.reset_index(drop=True)

        st.caption(f"{len(view)} of {len(df)} cases · select a row to open the side-by-side comparison")
        if view.empty:
            st.success("No cases match the current filters.")
        else:
            event = st.dataframe(
                view.drop(columns=["_failed", "_halluc"]),
                width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="failure_table",
                column_config={
                    "faithfulness": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                    "answer_relevance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                    "flagged_claim": st.column_config.TextColumn("first flagged claim", width="medium"),
                    "query": st.column_config.TextColumn(width="large"),
                },
            )
            selected = event.selection.rows
            if selected:
                cid = view.iloc[selected[0]]["id"]
                if st.session_state.get("_opened") != cid:  # auto-open once per new selection
                    st.session_state["_opened"] = cid
                    comparison(by_id[cid])
                elif st.button(f"🔍 Re-open comparison for {cid}"):
                    comparison(by_id[cid])
            else:
                st.session_state["_opened"] = None


# =========================================================================== 3. threshold simulator

with tab_sim:
    real = load_history(history_dir) if history_dir.exists() else []
    use_demo = st.toggle("Use synthetic demo history", value=not real,
                         help="Generated example PR runs for exploring the simulator before real history exists.")
    history = demo_history() if use_demo else real
    suffix = " (synthetic demo data)" if use_demo else ""
    if use_demo:
        st.warning("⚠️ **SYNTHETIC DEMO DATA.** These PR runs were generated for illustration. Turn this off to see "
                   f"real runs archived in `{history_dir}`" + ("." if real else " (none found yet)."))
    if not history:
        st.info(f"No archived runs in `{history_dir}`. Each `python -m src.harness` run archives one; in CI, download "
                "the `eval-report-*` artifacts into this folder.")
    else:
        base = report.thresholds if report else Thresholds.from_env()
        s1, s2 = st.columns([2, 1])
        with s1:
            pct_value = st.slider("Hallucination threshold (max allowed rate)", 1.0, 10.0,
                                  value=float(min(10.0, max(1.0, base.hallucination_threshold * 100))),
                                  step=0.5, format="%.1f%%")
        with s2:
            with st.expander("Other gates (held fixed)"):
                min_faith = st.number_input("Min faithfulness", 0.0, 1.0, base.min_faithfulness_score, 0.01)
                min_safety = st.number_input("Min safety pass rate", 0.0, 1.0, base.min_safety_score, 0.01)
        sim_t = Thresholds(hallucination_threshold=pct_value / 100, min_faithfulness_score=min_faith,
                           min_safety_score=min_safety)
        cur_t = sim_t.model_copy(update={"hallucination_threshold": base.hallucination_threshold})

        sim_rows, cur_rows = simulate(history, sim_t), simulate(history, cur_t)
        n_blocked = sum(r["blocked"] for r in sim_rows)
        n_halluc = sum(r["blocked_by_hallucination"] for r in sim_rows)
        n_cur = sum(r["blocked"] for r in cur_rows)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Historical PRs", len(history), border=True)
        k2.metric("Would be blocked", f"{n_blocked} ({n_blocked / len(history):.0%})", border=True,
                  delta=f"{n_blocked - n_cur:+d} vs current {base.hallucination_threshold:.1%}", delta_color="inverse")
        k3.metric("Blocked by hallucination gate", n_halluc, border=True)
        k4.metric("Would be approved", len(history) - n_blocked, border=True)
        if report:
            gate = evaluate_gate(report.metrics, sim_t)
            st.caption(f"Latest report under these thresholds: {APPROVED if gate.passed else BLOCKED}")

        # ---- charts (built in src/explorer.py so they can be tested / rendered standalone)
        df = status_frame(sim_rows)
        st.markdown(f"##### Hallucination rate per PR vs. simulated threshold{suffix}")
        st.altair_chart(per_pr_chart(df, sim_t.hallucination_threshold), width="stretch")
        st.markdown(f"##### PRs blocked across the 1-10% threshold range{suffix}")
        st.altair_chart(sweep_chart(history, sim_t), width="stretch")

        # ---- table view (accessible alternative to both charts + what-changed)
        table = df[["run", "created_at", "hallucination_rate", "mean_faithfulness", "safety_pass_rate", "status", "violations"]].copy()
        table["status"] = [f"{STATUS_ICON[x]} {x}" for x in table.status]
        table.insert(6, "at current threshold", ["🔴 Blocked" if r["blocked"] else "🟢 Approved" for r in cur_rows])
        changed = [a["blocked"] != b["blocked"] for a, b in zip(sim_rows, cur_rows)]
        table.insert(7, "changed", ["⚠️ yes" if c else "" for c in changed])
        only_changed = st.toggle(f"Only PRs whose outcome changes vs. current {base.hallucination_threshold:.1%} ({sum(changed)})")
        if only_changed:
            table = table[changed]
        st.dataframe(table, width="stretch", hide_index=True, column_config={
            "hallucination_rate": st.column_config.NumberColumn("hallucination", format="percent"),
            "mean_faithfulness": st.column_config.NumberColumn("faithfulness", format="%.3f"),
            "safety_pass_rate": st.column_config.NumberColumn("safety", format="percent"),
            "status": st.column_config.TextColumn("simulated status"),
        })
