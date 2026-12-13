"""CLI entry point for BTC Historical Price Trend RAG Analyzer."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.agent_graph import run_advisor_graph
from src.config import SUPPORTED_INTERVALS, interval_defaults, normalize_interval, settings
from src.data_fetcher import fetch_btc_history
from src.features import build_historical_windows
from src.rag_store import TrendRAGStore
from src.visualizer import plot_analog_comparison

console = Console()


def _apply_interval_defaults(args: argparse.Namespace) -> None:
    """Normalize interval and fill window/horizon/stride/gap when user only switches interval."""
    args.interval = normalize_interval(args.interval)
    defaults = interval_defaults(args.interval)
    if getattr(args, "window", None) is None:
        args.window = defaults["window_size"]
    if getattr(args, "horizon", None) is None:
        args.horizon = defaults["horizon_days"]
    if getattr(args, "stride", None) is None:
        args.stride = defaults["stride"]
    if getattr(args, "min_gap", None) is None:
        args.min_gap = defaults["min_gap_days"]


def cmd_update(args: argparse.Namespace) -> None:
    _apply_interval_defaults(args)
    console.print(f"[bold cyan]正在拉取 {args.symbol} ({args.interval}) 历史行情数据...[/bold cyan]")
    df = fetch_btc_history(symbol=args.symbol, interval=args.interval, force_refresh=True)
    fmt = "%Y-%m-%d" if args.interval == "1d" else "%Y-%m-%d %H:%M"
    console.print(
        f"[green]数据更新完成[/green]：共 {len(df)} 条K线 "
        f"({df['date'].iloc[0].strftime(fmt)} ~ {df['date'].iloc[-1].strftime(fmt)})"
    )

    console.print(
        f"[bold cyan]正在构建 RAG 向量索引 "
        f"(interval={args.interval}, window={args.window}, horizon={args.horizon}, stride={args.stride})...[/bold cyan]"
    )
    hist_windows, _ = build_historical_windows(
        df,
        window_size=args.window,
        horizon_days=args.horizon,
        stride=args.stride,
        interval=args.interval,
    )
    store = TrendRAGStore()
    store.build(hist_windows, window_size=args.window, horizon_days=args.horizon, interval=args.interval)
    console.print(
        f"[green]索引构建成功[/green]：共索引 {len(hist_windows)} 个历史走势片段（文本模式：{store.embedding_mode}）。"
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    _apply_interval_defaults(args)
    df = fetch_btc_history(symbol=args.symbol, interval=args.interval, force_refresh=args.refresh)
    hist_windows, current_window = build_historical_windows(
        df,
        window_size=args.window,
        horizon_days=args.horizon,
        stride=args.stride,
        interval=args.interval,
    )

    store = TrendRAGStore()
    if args.refresh or not store.exists(args.window, args.horizon, interval=args.interval):
        console.print("[cyan]未找到对应参数索引或已请求刷新，正在自动构建 RAG 索引...[/cyan]")
        store.build(hist_windows, window_size=args.window, horizon_days=args.horizon, interval=args.interval)
    else:
        store.load(args.window, args.horizon, interval=args.interval)

    matches = store.retrieve(
        current_window,
        top_k=args.top_k,
        min_gap_days=args.min_gap,
        use_dtw_rerank=not args.no_dtw,
    )

    # Display current market snapshot
    console.print(
        Panel(
            current_window.summary_text,
            title=f"当前 BTC 走势快照 ({current_window.start_date} ~ {current_window.end_date})",
            border_style="bright_blue",
        )
    )

    # Display top-K similar historical windows table
    table = Table(title=f"RAG 检索结果：历史最相似 Top {len(matches)} 走势及后续表现", show_lines=True)
    table.add_column("排名", justify="center", style="bold")
    table.add_column("历史区间", style="cyan")
    table.add_column("形态分类", style="magenta")
    table.add_column("综合相似度", justify="right", style="green")
    table.add_column("区间涨跌", justify="right")
    table.add_column("后续+7天", justify="right")
    table.add_column("后续+14天", justify="right")
    table.add_column("后续+30天", justify="right")
    table.add_column("后续最大回撤", justify="right", style="red")

    def fmt_ret(val: float | None) -> str:
        if val is None:
            return "-"
        color = "green" if val > 0 else ("red" if val < 0 else "white")
        return f"[{color}]{val:+.2f}%[/{color}]"

    for idx, m in enumerate(matches, start=1):
        w = m.window
        table.add_row(
            f"#{idx}",
            f"{w.start_date} ~ {w.end_date}",
            w.regime_label,
            f"{m.combined_score:.1%}",
            fmt_ret(w.period_return_pct),
            fmt_ret(w.future_returns.get("7d")),
            fmt_ret(w.future_returns.get("14d")),
            fmt_ret(w.future_returns.get("30d")),
            f"{w.future_max_drawdown_pct:+.2f}%" if w.future_max_drawdown_pct is not None else "-",
        )

    console.print(table)

    # Generate RAG investment advice
    result = run_advisor_graph(current_window, matches, use_llm=not args.no_llm)
    console.print(
        Panel(
            Markdown(result["advice"].replace("~", r"\~")),
            title=f"RAG 历史走势参考（模式: {result['mode']} | 模型: {result['model']}）",
            border_style="bright_green",
        )
    )

    if not args.no_plot:
        out_path = Path(args.plot_path) if args.plot_path else None
        saved = plot_analog_comparison(
            current_window,
            matches,
            output_path=out_path,
            interval=args.interval,
        )
        console.print(f"[bold green]走势对比图已保存至：[/bold green]{saved}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BTC 历史价格走势 RAG 检索与历史走势参考工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # update
    p_upd = subparsers.add_parser("update", help="拉取最新 BTC 历史数据并重建 RAG 索引")
    p_upd.add_argument("--symbol", default=settings.symbol, help="交易对，默认 BTCUSDT")
    p_upd.add_argument(
        "--interval",
        default=settings.interval,
        choices=SUPPORTED_INTERVALS,
        help=f"K线周期，支持 {', '.join(SUPPORTED_INTERVALS)}；默认 {settings.interval}",
    )
    p_upd.add_argument(
        "--window",
        type=int,
        default=None,
        help="走势窗口长度（按K线根数；按周期默认：1d=30，4h=42，1h=168，15m=192）",
    )
    p_upd.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="后续观察长度（按K线根数；按周期默认：1d=30，4h=180，1h=720，15m=2880）",
    )
    p_upd.add_argument("--stride", type=int, default=None, help="滑动步长（按K线根数）")
    p_upd.set_defaults(func=cmd_update)

    # analyze
    p_ana = subparsers.add_parser("analyze", help="检索与当前最相似的历史走势并生成历史走势参考")
    p_ana.add_argument("--symbol", default=settings.symbol, help="交易对，默认 BTCUSDT")
    p_ana.add_argument(
        "--interval",
        default=settings.interval,
        choices=SUPPORTED_INTERVALS,
        help=f"K线周期，支持 {', '.join(SUPPORTED_INTERVALS)}；默认 {settings.interval}",
    )
    p_ana.add_argument(
        "--window",
        type=int,
        default=None,
        help="当前对比窗口长度（按K线根数；按周期默认：1d=30，4h=42，1h=168，15m=192）",
    )
    p_ana.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="历史后续观察长度（按K线根数；按周期默认：1d=30，4h=180，1h=720，15m=2880）",
    )
    p_ana.add_argument("--stride", type=int, default=None, help="滑动步长（按K线根数）")
    p_ana.add_argument("--top-k", type=int, default=settings.top_k, help="返回最相似的历史片段数量，默认 5")
    p_ana.add_argument("--min-gap", type=int, default=None, help="历史片段间最小间隔天数（日历日）")
    p_ana.add_argument("--refresh", action="store_true", help="强制刷新最新市场数据并重建索引")
    p_ana.add_argument("--no-dtw", action="store_true", help="关闭 DTW 形态重排（速度更快）")
    p_ana.add_argument("--no-llm", action="store_true", help="仅使用本地量化统计模式，不调用 LLM")
    p_ana.add_argument("--no-plot", action="store_true", help="不生成走势对比图")
    p_ana.add_argument("--plot-path", default="", help="自定义走势对比图保存路径")
    p_ana.set_defaults(func=cmd_analyze)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
