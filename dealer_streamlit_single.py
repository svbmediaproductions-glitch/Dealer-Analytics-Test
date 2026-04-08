from __future__ import annotations

from io import BytesIO
from typing import Any
import zipfile

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

# Palette kept close to the original desktop app
BG = "#050505"
PANEL = "#101010"
CARD = "#181818"
BORDER = "#3a3a3a"
A1 = "#c1121f"
A2 = "#ffffff"
A3 = "#cfcfcf"
A4 = "#7f1d1d"
TEXT = "#f5f5f5"
DIM = "#b3b3b3"
WARN = "#ff6b6b"
DANGER = "#8b0000"

MONTHS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": DIM,
    "xtick.color": DIM,
    "ytick.color": DIM,
    "text.color": TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.5,
    "legend.facecolor": CARD,
    "legend.edgecolor": BORDER,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 10,
    "axes.labelsize": 8,
    "font.family": "monospace",
})


def fmt_gbp(x: float, _=None) -> str:
    return f"£{x/1e3:.0f}k" if abs(x) >= 1000 else f"£{x:.0f}"


def fmt_pct(x: float, _=None) -> str:
    return f"{x:.1f}%"


def fmt_int(x: float, _=None) -> str:
    return f"{x:,.0f}"


def load_excel(file_obj: Any) -> pd.DataFrame:
    """Load and normalise the uploaded Excel file. Mirrors the Tkinter app logic."""
    df = pd.read_excel(file_obj, sheet_name="Raw data")
    df.columns = [str(c).strip() for c in df.columns]

    rev_col = next((c for c in df.columns if "BUYING PRICE" in c.upper()), None)
    if rev_col:
        df = df.rename(columns={rev_col: "Revenue"})

    if "Revenue" not in df.columns:
        df["Revenue"] = 0
    if "Quantity" not in df.columns:
        df["Quantity"] = 0

    df["Revenue"] = pd.to_numeric(df.get("Revenue", 0), errors="coerce").fillna(0.0)
    df["Quantity"] = pd.to_numeric(df.get("Quantity", 0), errors="coerce").fillna(0.0)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    else:
        df["Date"] = pd.NaT

    for col in ["ProcessYear", "ProcessMonth", "ProcessDay"]:
        df[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce")

    if df["Date"].notna().any():
        df.loc[df["ProcessYear"].isna(), "ProcessYear"] = df.loc[df["ProcessYear"].isna(), "Date"].dt.year
        df.loc[df["ProcessMonth"].isna(), "ProcessMonth"] = df.loc[df["ProcessMonth"].isna(), "Date"].dt.month
        df.loc[df["ProcessDay"].isna(), "ProcessDay"] = df.loc[df["ProcessDay"].isna(), "Date"].dt.day

    df["ProcessYear"] = df["ProcessYear"].fillna(0).astype(int)
    df["ProcessMonth"] = df["ProcessMonth"].fillna(0).astype(int)
    df["ProcessDay"] = df["ProcessDay"].fillna(0).astype(int)

    valid = (df["ProcessYear"] >= 1900) & (df["ProcessMonth"].between(1, 12))
    df["YearMonthDate"] = pd.NaT
    if valid.any():
        dt = pd.to_datetime(
            {
                "year": df.loc[valid, "ProcessYear"],
                "month": df.loc[valid, "ProcessMonth"],
                "day": 1,
            },
            errors="coerce",
        )
        df.loc[valid, "YearMonthDate"] = dt.values

    df["MonthName"] = df["ProcessMonth"].map(MONTHS).fillna("Unknown")
    df["YearMonth"] = np.where(
        valid,
        df["ProcessYear"].astype(str) + "-" + df["ProcessMonth"].map(lambda x: f"{int(x):02d}"),
        "",
    )
    df["YearMonthLabel"] = df["YearMonthDate"].dt.strftime("%b %Y").fillna(df["MonthName"])

    sort_date = df["YearMonthDate"].where(df["YearMonthDate"].notna(), df["Date"])
    dealer_col = "Dealer" if "Dealer" in df.columns else df.columns[0]
    part_col = "Part_Number" if "Part_Number" in df.columns else df.columns[0]
    df = (
        df.assign(_sort_date=sort_date)
        .sort_values(["_sort_date", dealer_col, part_col], na_position="last")
        .drop(columns="_sort_date")
    )
    return df


def apply_filters(df_raw: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    df = df_raw.copy()
    if not filters:
        return df

    if filters.get("div") and filters["div"] != "All":
        df = df[df["PP Division"] == filters["div"]]
    if filters.get("area") and filters["area"] != "All":
        df = df[df["Customer Area"] == filters["area"]]
    if filters.get("dealer") and filters["dealer"] != "All":
        df = df[df["Dealer"] == filters["dealer"]]
    if filters.get("year") and filters["year"] != "All":
        df = df[df["ProcessYear"].astype(str) == str(filters["year"])]

    try:
        minrev = float(filters.get("minrev", 0) or 0)
        if minrev > 0:
            df = df[df["Revenue"] >= minrev]
    except Exception:
        pass

    month_nums = sorted([int(m) for m in df_raw["ProcessMonth"].dropna().unique() if int(m) in MONTHS])
    name_to_num = {MONTHS[m]: m for m in month_nums}
    mf = filters.get("mfrom", "All")
    mt = filters.get("mto", "All")
    if mf != "All" and mf in name_to_num:
        df = df[df["ProcessMonth"] >= name_to_num[mf]]
    if mt != "All" and mt in name_to_num:
        df = df[df["ProcessMonth"] <= name_to_num[mt]]

    return df.copy()


def filter_info(df: pd.DataFrame) -> dict[str, Any]:
    years = sorted([str(int(y)) for y in df["ProcessYear"].dropna().unique() if int(y) > 0]) if len(df) else []
    return {
        "rows": len(df),
        "dealers": int(df["Dealer"].nunique()) if len(df) else 0,
        "revenue": float(df["Revenue"].sum()) if len(df) else 0.0,
        "years": years,
    }


def sorted_periods(df: pd.DataFrame | None) -> list[pd.Timestamp]:
    if df is None or "YearMonthDate" not in df.columns:
        return []
    return list(df["YearMonthDate"].dropna().drop_duplicates().sort_values())


def period_labels(periods: list[Any], compact: bool = False) -> list[str]:
    fmt = "%b %y" if compact else "%b %Y"
    out: list[str] = []
    for p in periods:
        try:
            out.append(pd.Timestamp(p).strftime(fmt))
        except Exception:
            out.append(str(p))
    return out


def period_series(df: pd.DataFrame, metric: str = "Revenue", extra_group: list[str] | None = None) -> pd.Series:
    group_cols = ["YearMonthDate"] + (extra_group or [])
    if metric == "Revenue":
        s = df.groupby(group_cols)["Revenue"].sum()
    elif metric == "Quantity":
        s = df.groupby(group_cols)["Quantity"].sum()
    elif metric == "Avg Order Value":
        s = df.groupby(group_cols)["Revenue"].mean()
    elif metric == "Transaction Count":
        s = df.groupby(group_cols)["Revenue"].count()
    else:
        s = df.groupby(group_cols)["Revenue"].sum()
    return s.sort_index()


def metric_value(df: pd.DataFrame | None, metric: str = "Revenue") -> float:
    if df is None or len(df) == 0:
        return 0.0
    if metric == "Revenue":
        return float(df["Revenue"].sum())
    if metric == "Quantity":
        return float(df["Quantity"].sum())
    if metric == "Avg Order Value":
        return float(df["Revenue"].mean())
    if metric == "Transaction Count":
        return float(len(df))
    return float(df["Revenue"].sum())


def territory_field(df: pd.DataFrame) -> str:
    for col in ["Territory", "Region", "Area Manager", "Customer Area"]:
        if col in df.columns:
            return col
    return "Customer Area"


def comparison_frames(df: pd.DataFrame, mode: str):
    if df is None or len(df) == 0:
        return None, None, "", ""
    periods = sorted_periods(df)
    years = sorted([int(y) for y in df["ProcessYear"].dropna().astype(int).unique() if int(y) > 0])
    if mode == "MoM":
        if len(periods) < 2:
            return None, None, "", ""
        cur_p, prev_p = periods[-1], periods[-2]
        return (
            df[df["YearMonthDate"] == cur_p],
            df[df["YearMonthDate"] == prev_p],
            pd.Timestamp(cur_p).strftime("%b %Y"),
            pd.Timestamp(prev_p).strftime("%b %Y"),
        )
    if mode == "YoY":
        if len(years) < 2:
            return None, None, "", ""
        cur_y, prev_y = years[-1], years[-2]
        return df[df["ProcessYear"] == cur_y], df[df["ProcessYear"] == prev_y], str(cur_y), str(prev_y)
    if mode == "YTD vs PYTD":
        if len(years) < 2:
            return None, None, "", ""
        cur_y, prev_y = years[-1], years[-2]
        max_month = int(df[df["ProcessYear"] == cur_y]["ProcessMonth"].max())
        cur = df[(df["ProcessYear"] == cur_y) & (df["ProcessMonth"] <= max_month)]
        prev = df[(df["ProcessYear"] == prev_y) & (df["ProcessMonth"] <= max_month)]
        return cur, prev, f"{cur_y} YTD", f"{prev_y} YTD"
    return None, None, "", ""


def dealer_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["Dealer", "Revenue", "Quantity", "Transactions", "Parts", "AvgOrder"])
    s = df.groupby("Dealer").agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Transactions=("Revenue", "count"),
        Parts=("Part_Number", "nunique"),
        AvgOrder=("Revenue", "mean"),
    ).reset_index()
    return s.sort_values("Revenue", ascending=False).reset_index(drop=True)


def threshold_action_frame(df: pd.DataFrame, target: float, window: float, min_txn: int, group: str) -> pd.DataFrame:
    if group == "Overall":
        base = df.groupby("Dealer").agg(
            Revenue=("Revenue", "sum"),
            Txns=("Revenue", "count"),
            Quantity=("Quantity", "sum"),
            GroupValue=("PP Division", lambda x: x.mode().iat[0] if not x.mode().empty else "—"),
        ).reset_index()
        group_cols = ["Dealer"]
    elif group == "PP Division":
        base = df.groupby(["Dealer", "PP Division"]).agg(
            Revenue=("Revenue", "sum"),
            Txns=("Revenue", "count"),
            Quantity=("Quantity", "sum"),
        ).reset_index().rename(columns={"PP Division": "GroupValue"})
        group_cols = ["Dealer", "GroupValue"]
    elif group == "Customer Area":
        base = df.groupby(["Dealer", "Customer Area"]).agg(
            Revenue=("Revenue", "sum"),
            Txns=("Revenue", "count"),
            Quantity=("Quantity", "sum"),
        ).reset_index().rename(columns={"Customer Area": "GroupValue"})
        group_cols = ["Dealer", "GroupValue"]
    else:
        base = df.groupby(["Dealer", "YearMonthDate"]).agg(
            Revenue=("Revenue", "sum"),
            Txns=("Revenue", "count"),
            Quantity=("Quantity", "sum"),
        ).reset_index()
        base["GroupValue"] = base["YearMonthDate"].dt.strftime("%b %Y")
        group_cols = ["Dealer", "GroupValue"]

    base = base[base["Txns"] >= min_txn].copy()
    if base.empty:
        return base

    base["Gap"] = target - base["Revenue"]
    base["Gap"] = base["Gap"].clip(lower=0)
    base["GapPct"] = np.where(target > 0, base["Gap"] / target * 100, 0)
    avg_unit_price = np.where(base["Quantity"] > 0, base["Revenue"] / base["Quantity"], np.nan)
    base["UnitsToTarget"] = np.where(
        (base["Gap"] > 0) & np.isfinite(avg_unit_price) & (avg_unit_price > 0),
        np.ceil(base["Gap"] / avg_unit_price),
        0,
    )

    if group == "Overall":
        part_base = df.groupby(["Dealer", "Part_Number"]).agg(
            PartRevenue=("Revenue", "sum"), PartQty=("Quantity", "sum")
        ).reset_index()
    elif group == "PP Division":
        part_base = df.groupby(["Dealer", "PP Division", "Part_Number"]).agg(
            PartRevenue=("Revenue", "sum"), PartQty=("Quantity", "sum")
        ).reset_index().rename(columns={"PP Division": "GroupValue"})
    elif group == "Customer Area":
        part_base = df.groupby(["Dealer", "Customer Area", "Part_Number"]).agg(
            PartRevenue=("Revenue", "sum"), PartQty=("Quantity", "sum")
        ).reset_index().rename(columns={"Customer Area": "GroupValue"})
    else:
        part_base = df.groupby(["Dealer", "YearMonthDate", "Part_Number"]).agg(
            PartRevenue=("Revenue", "sum"), PartQty=("Quantity", "sum")
        ).reset_index()
        part_base["GroupValue"] = part_base["YearMonthDate"].dt.strftime("%b %Y")

    top_parts = (
        part_base.sort_values(group_cols + ["PartRevenue"], ascending=[True] * len(group_cols) + [False])
        .drop_duplicates(group_cols)
        .rename(columns={
            "Part_Number": "RecommendedPart",
            "PartRevenue": "RecommendedPartRevenue",
            "PartQty": "RecommendedPartQty",
        })
    )
    base = base.merge(
        top_parts[group_cols + ["RecommendedPart", "RecommendedPartRevenue", "RecommendedPartQty"]],
        how="left",
        on=group_cols,
    )

    def classify(row: pd.Series) -> str:
        if row["Revenue"] >= target:
            return "✓ Exceeds"
        if row["Revenue"] >= target * (1 - window):
            return "⚑ Near Miss"
        return "✗ Below"

    def action(row: pd.Series) -> str:
        if row["Revenue"] >= target:
            return "No action"
        if row["Revenue"] >= target * (1 - window):
            return "Chase now"
        return "Monitor"

    base["Status"] = base.apply(classify, axis=1)
    base["Action"] = base.apply(action, axis=1)
    return base.sort_values(["Revenue", "Txns"], ascending=[False, False]).reset_index(drop=True)


def insights_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    if df is None or len(df) == 0:
        return {}
    periods = sorted_periods(df)
    if not periods:
        return {}
    latest = periods[-1]
    prev = periods[-2] if len(periods) >= 2 else None

    dealer_period = df.groupby(["Dealer", "YearMonthDate"]).agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Txns=("Revenue", "count"),
    ).reset_index()
    rev_piv = dealer_period.pivot(index="Dealer", columns="YearMonthDate", values="Revenue").fillna(0)
    latest_rev = rev_piv.get(latest, pd.Series(dtype=float))
    prev_rev = rev_piv.get(prev, pd.Series(0, index=rev_piv.index)) if prev is not None else pd.Series(0, index=rev_piv.index)
    delta = latest_rev.subtract(prev_rev, fill_value=0)
    pct = np.where(prev_rev.replace(0, np.nan).notna(), delta / prev_rev.replace(0, np.nan) * 100, np.nan)
    changes = pd.DataFrame({
        "Dealer": rev_piv.index,
        "LatestRevenue": latest_rev.values,
        "PreviousRevenue": prev_rev.reindex(rev_piv.index).values,
        "DeltaRevenue": delta.values,
        "DeltaPct": pct,
    }).sort_values("DeltaRevenue", ascending=False)
    gains = changes.head(10).reset_index(drop=True)
    declines = changes.sort_values("DeltaRevenue").head(10).reset_index(drop=True)

    med = rev_piv.median(axis=1).replace(0, np.nan)
    spikes = pd.DataFrame({
        "Dealer": rev_piv.index,
        "LatestRevenue": latest_rev.values,
        "MedianRevenue": med.reindex(rev_piv.index).values,
        "SpikeMultiple": np.where(
            med.reindex(rev_piv.index).fillna(0).values > 0,
            latest_rev.values / med.reindex(rev_piv.index).fillna(np.nan).values,
            np.nan,
        ),
    })
    spikes = spikes[(spikes["SpikeMultiple"] >= 1.75) & (spikes["LatestRevenue"] > 0)].sort_values("SpikeMultiple", ascending=False).head(12)

    dormant = pd.DataFrame(columns=["Dealer", "PreviousRevenue", "LatestRevenue"])
    if prev is not None:
        dormant = changes[(changes["PreviousRevenue"] > 0) & (changes["LatestRevenue"] == 0)][["Dealer", "PreviousRevenue", "LatestRevenue"]].sort_values("PreviousRevenue", ascending=False).head(12)

    outlier_cut = df["Revenue"].quantile(0.99) if len(df) > 10 else df["Revenue"].max()
    outliers = df[df["Revenue"] >= outlier_cut][[c for c in ["Dealer", "Part_Number", "PartDesc", "Revenue", "Date", "PP Division"] if c in df.columns]].sort_values("Revenue", ascending=False).head(15)

    mix = df.groupby(["YearMonthDate", "PP Division"])["Revenue"].sum().unstack(fill_value=0)
    mix_shift = pd.DataFrame(columns=["Division", "LatestShare", "PreviousShare", "ShareChangePctPts"])
    if len(mix) >= 2:
        latest_mix = mix.iloc[-1] / max(mix.iloc[-1].sum(), 1)
        prev_mix = mix.iloc[-2] / max(mix.iloc[-2].sum(), 1)
        mix_shift = pd.DataFrame({
            "Division": latest_mix.index,
            "LatestShare": latest_mix.values * 100,
            "PreviousShare": prev_mix.reindex(latest_mix.index).values * 100,
            "ShareChangePctPts": (latest_mix - prev_mix.reindex(latest_mix.index)).values * 100,
        }).sort_values("ShareChangePctPts", key=lambda s: s.abs(), ascending=False)

    return {
        "latest_period": pd.Timestamp(latest),
        "previous_period": pd.Timestamp(prev) if prev is not None else None,
        "gains": gains,
        "declines": declines,
        "spikes": spikes,
        "dormant": dormant,
        "outliers": outliers,
        "mix_shift": mix_shift,
    }


def revenue_decomposition(df: pd.DataFrame) -> pd.DataFrame | None:
    periods = sorted_periods(df)
    if df is None or len(df) == 0 or len(periods) < 2:
        return None
    cur = df[df["YearMonthDate"] == periods[-1]]
    prev = df[df["YearMonthDate"] == periods[-2]]

    d0 = max(prev["Dealer"].nunique(), 1)
    d1 = max(cur["Dealer"].nunique(), 1)
    t0 = len(prev) / d0
    t1 = len(cur) / d1
    a0 = prev["Revenue"].mean() if len(prev) else 0
    a1 = cur["Revenue"].mean() if len(cur) else 0

    base = d0 * t0 * a0
    effect_dealers = (d1 - d0) * t0 * a0
    effect_txn_rate = d1 * (t1 - t0) * a0
    effect_avg_order = d1 * t1 * (a1 - a0)
    end = d1 * t1 * a1

    return pd.DataFrame({
        "Step": ["Previous Revenue", "Active Dealers", "Txn per Dealer", "Avg Order", "Current Revenue"],
        "Value": [base, effect_dealers, effect_txn_rate, effect_avg_order, end],
    })


def export_dealer_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Dealer").agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Transactions=("Revenue", "count"),
        Parts=("Part_Number", "nunique"),
        AvgOrder=("Revenue", "mean"),
        MaxOrder=("Revenue", "max"),
        TopDivision=("PP Division", lambda x: x.mode().iat[0] if not x.mode().empty else "—"),
    ).reset_index().sort_values("Revenue", ascending=False)


def export_monthly_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby(["Dealer", "ProcessMonth", "PP Division", "Customer Area"]).agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Transactions=("Revenue", "count"),
    ).reset_index()
    s["MonthName"] = s["ProcessMonth"].map(MONTHS)
    return s


def export_product_rankings(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["Part_Number", "PartDesc", "PP Division"]).agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Transactions=("Revenue", "count"),
        AvgPrice=("Revenue", "mean"),
        Dealers=("Dealer", "nunique"),
    ).reset_index().sort_values("Revenue", ascending=False)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def create_exec_summary_pdf_bytes(df: pd.DataFrame) -> bytes:
    insights = insights_snapshot(df)
    dealer_sum = dealer_summary(df)
    thresh = threshold_action_frame(df, 50000, 0.15, 5, "Overall")
    periods = sorted_periods(df)

    out = BytesIO()
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.02, 0.94, "Dealer Analytics Executive Summary", fontsize=20, fontweight="bold", color=TEXT)
        ax.text(0.02, 0.89, f"Filtered rows: {len(df):,}   |   Dealers: {df['Dealer'].nunique()}   |   Revenue: £{df['Revenue'].sum():,.0f}", fontsize=11, color=TEXT)
        p_start = period_labels(periods[:1])[-1] if periods else "—"
        p_end = period_labels(periods[-1:])[-1] if periods else "—"
        ax.text(0.02, 0.84, f"Periods covered: {p_start} to {p_end}", fontsize=10, color=DIM)
        bullets = [
            f"Top dealer: {dealer_sum.iloc[0]['Dealer']} (£{dealer_sum.iloc[0]['Revenue']:,.0f})" if len(dealer_sum) else "Top dealer: —",
            f"Biggest current mover: {insights['gains'].iloc[0]['Dealer']} (+£{insights['gains'].iloc[0]['DeltaRevenue']:,.0f})" if len(insights.get('gains', [])) else "Biggest current mover: —",
            f"Threshold near misses: {len(thresh[thresh['Status'] == '⚑ Near Miss'])}" if thresh is not None and len(thresh) else "Threshold near misses: —",
            "Commentary placeholder: note key drivers, risks, and actions here.",
            "Commentary placeholder: note account manager follow-ups here.",
        ]
        y = 0.75
        for bullet in bullets:
            ax.text(0.04, y, "• " + bullet, fontsize=11, color=TEXT)
            y -= 0.07
        pdf.savefig(fig, facecolor=BG, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        ax1, ax2, ax3, ax4 = axes.flatten()

        try:
            monthly = period_series(df, "Revenue", ["PP Division"]).unstack(fill_value=0)
            x = np.arange(len(monthly.index))
            bottom = np.zeros(len(monthly.index))
            colors = [A1, A3, A4, A2]
            for i, col in enumerate(monthly.columns):
                vals = monthly[col].values
                ax1.bar(x, vals, bottom=bottom, color=colors[i % len(colors)], edgecolor="none", label=col)
                bottom += vals
            ax1.set_xticks(x)
            ax1.set_xticklabels(period_labels(list(monthly.index), compact=True), fontsize=8)
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax1.set_title("Monthly Revenue by Division")
            ax1.legend(fontsize=7)
            ax1.grid(axis="y")
        except Exception:
            ax1.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax1.transAxes)

        try:
            topd = dealer_sum.head(10).sort_values("Revenue")
            ax2.barh(range(len(topd)), topd["Revenue"], color=A1, edgecolor="none")
            ax2.set_yticks(range(len(topd)))
            ax2.set_yticklabels(topd["Dealer"], fontsize=7)
            ax2.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax2.set_title("Top Dealers")
            ax2.grid(axis="x")
        except Exception:
            ax2.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax2.transAxes)

        try:
            terr = territory_field(df)
            terr_s = df.groupby(terr)["Revenue"].sum().sort_values()
            ax3.barh(range(len(terr_s)), terr_s.values, color=A3, edgecolor="none")
            ax3.set_yticks(range(len(terr_s)))
            ax3.set_yticklabels(terr_s.index, fontsize=7)
            ax3.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax3.set_title(f"{terr} Revenue")
            ax3.grid(axis="x")
        except Exception:
            ax3.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax3.transAxes)

        try:
            mix = df.groupby("PP Division")["Revenue"].sum()
            ax4.pie(mix, labels=mix.index, autopct="%1.0f%%", colors=[A1, A3, A4, A2][:len(mix)], startangle=120, wedgeprops=dict(edgecolor=BG, linewidth=2), textprops=dict(color=TEXT, fontsize=8))
            ax4.set_title("Division Mix")
        except Exception:
            ax4.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax4.transAxes)

        fig.tight_layout(pad=1.4)
        pdf.savefig(fig, facecolor=BG, bbox_inches="tight")
        plt.close(fig)

    out.seek(0)
    return out.getvalue()


def create_chart_pack_zip_bytes(df: pd.DataFrame) -> bytes:
    out = BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        def save_fig(fig: plt.Figure, name: str) -> None:
            buf = BytesIO()
            fig.savefig(buf, dpi=150, bbox_inches="tight", facecolor=BG)
            plt.close(fig)
            zf.writestr(name, buf.getvalue())

        fig, ax = plt.subplots(figsize=(10, 5))
        try:
            m = df.groupby(["ProcessMonth", "PP Division"])["Revenue"].sum().unstack(fill_value=0)
            m.plot(kind="bar", ax=ax, color=[A1, A3, A4][:len(m.columns)], stacked=True, edgecolor="none")
            ax.set_xticklabels([MONTHS.get(int(t.get_text()), t.get_text()) for t in ax.get_xticklabels()], rotation=0)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Monthly Revenue by Division")
            ax.legend()
            ax.grid(axis="y")
            ax.set_xlabel("")
        except Exception:
            pass
        save_fig(fig, "01_monthly_revenue.png")

        fig, ax = plt.subplots(figsize=(10, 7))
        try:
            t20 = df.groupby("Dealer")["Revenue"].sum().nlargest(20).sort_values()
            ax.barh(range(len(t20)), t20.values, color=A1, edgecolor="none")
            ax.set_yticks(range(len(t20)))
            ax.set_yticklabels(t20.index, fontsize=8)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top 20 Dealers")
            ax.grid(axis="x")
        except Exception:
            pass
        save_fig(fig, "02_top_dealers.png")

        fig, ax = plt.subplots(figsize=(10, 5))
        try:
            dr = df.groupby("Dealer")["Revenue"].sum().sort_values(ascending=False)
            cum = dr.cumsum() / dr.sum() * 100
            ax.fill_between(range(len(cum)), cum.values, alpha=0.15, color=A1)
            ax.plot(cum.values, color=A1, linewidth=2)
            ax.axhline(80, color=WARN, linestyle="--", linewidth=1.5, label="80%")
            ax.set_xlabel("Dealers (ranked)")
            ax.set_ylabel("Cumulative %")
            ax.set_title("Dealer Pareto")
            ax.legend()
            ax.grid()
        except Exception:
            pass
        save_fig(fig, "03_pareto.png")

        fig, ax = plt.subplots(figsize=(10, 7))
        try:
            tp = df.groupby("Part_Number")["Revenue"].sum().nlargest(20).sort_values()
            ax.barh(range(len(tp)), tp.values, color=A4, edgecolor="none")
            ax.set_yticks(range(len(tp)))
            ax.set_yticklabels(tp.index, fontsize=8)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top 20 Parts by Revenue")
            ax.grid(axis="x")
        except Exception:
            pass
        save_fig(fig, "04_top_parts.png")
    out.seek(0)
    return out.getvalue()


# ---- Streamlit UI ----

from io import BytesIO
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Dealer Analytics Platform", layout="wide")

st.markdown(
    f"""
    <style>
        .stApp {{ background-color: {BG}; color: {TEXT}; }}
        .block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; }}
        div[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {BORDER}; padding: 0.5rem 0.75rem; border-radius: 1rem; }}
        div[data-baseweb="select"] > div {{ background-color: {CARD}; }}
        div[data-testid="stFileUploader"] section {{ background-color: {CARD}; }}
        .small-note {{ color: {DIM}; font-size: 0.9rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_load_excel(file_bytes: bytes) -> pd.DataFrame:
    return load_excel(BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def cached_pdf(df: pd.DataFrame) -> bytes:
    return create_exec_summary_pdf_bytes(df)


@st.cache_data(show_spinner=False)
def cached_chart_zip(df: pd.DataFrame) -> bytes:
    return create_chart_pack_zip_bytes(df)


def metric_card_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def safe_plot(fig: plt.Figure) -> None:
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def chart_none(ax: plt.Axes, msg: str = "No data") -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color=DIM, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def sidebar_filters(df_raw: pd.DataFrame) -> dict[str, str | float]:
    month_nums = sorted([int(m) for m in df_raw["ProcessMonth"].dropna().unique() if int(m) in MONTHS])
    month_names = ["All"] + [MONTHS[m] for m in month_nums]
    years = ["All"] + [str(int(y)) for y in sorted(df_raw["ProcessYear"].dropna().unique()) if int(y) > 0]

    st.sidebar.header("Filters")
    div = st.sidebar.selectbox("PP Division", ["All"] + sorted(df_raw["PP Division"].dropna().astype(str).unique()), key="flt_div")
    area = st.sidebar.selectbox("Customer Area", ["All"] + sorted(df_raw["Customer Area"].dropna().astype(str).unique()), key="flt_area")
    dealer = st.sidebar.selectbox("Dealer", ["All"] + sorted(df_raw["Dealer"].dropna().astype(str).unique()), key="flt_dealer")
    year = st.sidebar.selectbox("Year", years, key="flt_year")
    mfrom = st.sidebar.selectbox("Month From", month_names, key="flt_mfrom")
    mto = st.sidebar.selectbox("Month To", month_names, key="flt_mto")
    minrev = st.sidebar.number_input("Min Revenue £", min_value=0.0, value=float(st.session_state.get("flt_minrev", 0.0)), step=100.0, key="flt_minrev")

    filters = {
        "div": div,
        "area": area,
        "dealer": dealer,
        "year": year,
        "mfrom": mfrom,
        "mto": mto,
        "minrev": minrev,
    }

    st.sidebar.divider()
    st.sidebar.subheader("Saved Views")
    if "saved_views" not in st.session_state:
        st.session_state.saved_views = {}
    names = [""] + sorted(st.session_state.saved_views.keys())
    selected_view = st.sidebar.selectbox("View", names, key="selected_view")
    save_name = st.sidebar.text_input("Save current view as", key="save_view_name")
    c1, c2, c3 = st.sidebar.columns(3)
    if c1.button("Load") and selected_view:
        for k, v in st.session_state.saved_views[selected_view].items():
            st.session_state[f"flt_{k}"] = v
        st.rerun()
    if c2.button("Save") and save_name.strip():
        st.session_state.saved_views[save_name.strip()] = {
            "div": div,
            "area": area,
            "dealer": dealer,
            "year": year,
            "mfrom": mfrom,
            "mto": mto,
            "minrev": minrev,
        }
        st.sidebar.success(f"Saved '{save_name.strip()}'")
    if c3.button("Delete") and selected_view:
        st.session_state.saved_views.pop(selected_view, None)
        st.rerun()

    return filters


def dashboard_tab(df: pd.DataFrame) -> None:
    insights = insights_snapshot(df)
    periods = sorted_periods(df)
    latest_label = periods[-1].strftime("%b %Y") if periods else "—"
    rev = df["Revenue"].sum()
    qty = df["Quantity"].sum()
    nd = df["Dealer"].nunique()
    nparts = df["Part_Number"].nunique()
    avg_d = df.groupby("Dealer")["Revenue"].sum().mean() if nd else 0
    peak_period = df.groupby("YearMonthDate")["Revenue"].sum().idxmax() if periods else None
    peak_text = pd.Timestamp(peak_period).strftime("%b %Y") if pd.notna(peak_period) else "—"

    metric_card_row([
        ("Total Revenue", f"£{rev:,.0f}"),
        ("Units Sold", f"{qty:,.0f}"),
        ("Active Dealers", str(nd)),
        ("Unique Parts", str(nparts)),
        ("Avg Rev/Dealer", f"£{avg_d:,.0f}"),
        ("Latest Period", latest_label),
        ("Peak Period", peak_text),
    ])

    c1, c2, c3 = st.columns(3)
    with c1:
        fig, ax = plt.subplots(figsize=(5.2, 3))
        try:
            m = period_series(df, "Revenue", ["PP Division"]).unstack(fill_value=0)
            x = np.arange(len(m.index))
            bottom = np.zeros(len(m.index))
            colors = [A1, A3, A4, A2]
            for i, col in enumerate(m.columns):
                vals = m[col].values
                ax.bar(x, vals, bottom=bottom, color=colors[i % len(colors)], edgecolor="none", label=col)
                bottom = bottom + vals
            ax.set_xticks(x)
            ax.set_xticklabels(period_labels(list(m.index), compact=True), fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Monthly Revenue by Division")
            ax.legend(fontsize=7)
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            t10 = dealer_summary(df).head(10).sort_values("Revenue")
            ax.barh(range(len(t10)), t10["Revenue"].values, color=A1, edgecolor="none", height=0.62)
            ax.set_yticks(range(len(t10)))
            ax.set_yticklabels(t10["Dealer"], fontsize=7)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top 10 Dealers")
            ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
        st.dataframe(dealer_summary(df).head(10), use_container_width=True, hide_index=True)
    with c3:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            terr = territory_field(df)
            area = df.groupby(terr)["Revenue"].sum().sort_values()
            ax.barh(range(len(area)), area.values, color=A3, edgecolor="none")
            ax.set_yticks(range(len(area)))
            ax.set_yticklabels(area.index, fontsize=8)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title(f"{terr} Revenue")
            ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    c4, c5, c6 = st.columns(3)
    with c4:
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        try:
            dr = df.groupby("Dealer")["Revenue"].sum().sort_values(ascending=False)
            cum = dr.cumsum() / max(dr.sum(), 1) * 100
            ax.fill_between(range(len(cum)), cum.values, alpha=0.12, color=A1)
            ax.plot(cum.values, color=A1, linewidth=2)
            ax.axhline(80, color=WARN, linestyle="--", linewidth=1, label="80%")
            n80 = int((cum <= 80).sum())
            ax.axvline(n80, color=WARN, linestyle=":", linewidth=1)
            ax.text(n80 + 1, 4, f"{n80} dealers", color=WARN, fontsize=7)
            ax.set_xlabel("Dealers (ranked)")
            ax.set_ylabel("Cumulative %")
            ax.set_title("Revenue Concentration")
            ax.legend(fontsize=7)
            ax.grid()
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with c5:
        fig, ax = plt.subplots(figsize=(4.8, 2.8))
        try:
            d = df.groupby("PP Division")["Revenue"].sum()
            ax.pie(d, labels=d.index, autopct="%1.0f%%", colors=[A1, A3, A4, A2][:len(d)], startangle=120, wedgeprops=dict(edgecolor=BG, linewidth=2), textprops=dict(color=TEXT, fontsize=8))
            ax.set_title("Division Mix")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with c6:
        st.subheader("Alerts & Movers")
        lines: list[str] = []
        spikes = insights.get("spikes", pd.DataFrame()).head(3)
        dormant = insights.get("dormant", pd.DataFrame()).head(3)
        gains = insights.get("gains", pd.DataFrame()).head(3)
        if len(spikes):
            for _, row in spikes.iterrows():
                lines.append(f"Spike: {row['Dealer']} at {row['SpikeMultiple']:.1f}x median")
        if len(dormant):
            for _, row in dormant.iterrows():
                lines.append(f"Dormant: {row['Dealer']} dropped to £0 in {latest_label}")
        if len(gains):
            for _, row in gains.iterrows():
                lines.append(f"Gain: {row['Dealer']} +£{row['DeltaRevenue']:,.0f}")
        if not lines:
            lines = ["No material alerts on current filtered view"]
        for line in lines[:9]:
            st.write("• " + line)


def explorer_tab(df: pd.DataFrame) -> None:
    c1, c2, c3 = st.columns([2, 1.5, 1])
    query = c1.text_input("Search")
    search_col = c2.selectbox("In", ["All Columns"] + list(df.columns))
    limit = c3.number_input("Preview rows", min_value=100, max_value=20000, value=2000, step=100)

    dff = df.copy()
    if query.strip():
        q = query.strip().lower()
        if search_col == "All Columns":
            mask = dff.apply(lambda r: any(q in str(v).lower() for v in r), axis=1)
        else:
            mask = dff[search_col].astype(str).str.lower().str.contains(q, na=False)
        dff = dff[mask]

    st.caption(f"{min(len(dff), int(limit)):,} / {len(dff):,} rows shown")
    st.dataframe(dff.head(int(limit)), use_container_width=True, hide_index=True)
    st.download_button("Download filtered explorer CSV", df_to_csv_bytes(dff), file_name="explorer_filtered.csv", mime="text/csv")


def trends_tab(df: pd.DataFrame) -> None:
    c1, c2, c3 = st.columns([1.2, 1, 1])
    sel = c1.selectbox("Dealer", ["All"] + sorted(df["Dealer"].unique()))
    metric = c2.selectbox("Metric", ["Revenue", "Quantity", "Avg Order Value", "Transaction Count"])
    mode = c3.selectbox("Compare", ["MoM", "YoY", "YTD vs PYTD", "None"])

    dff = df[df["Dealer"] == sel] if sel != "All" else df
    if len(dff) == 0:
        st.info("No data for this selection")
        return

    row1 = st.columns(3)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(5.1, 3))
        try:
            data = period_series(dff, metric, ["PP Division"]).unstack(fill_value=0)
            x = np.arange(len(data.index))
            for i, col in enumerate(data.columns):
                color = [A1, A3, A4, A2][i % 4]
                ax.plot(x, data[col].values, marker="o", linewidth=2, color=color, label=col, markersize=5)
                ax.fill_between(x, data[col].values, alpha=0.06, color=color)
            ax.set_xticks(x)
            ax.set_xticklabels(period_labels(list(data.index), compact=True), fontsize=8)
            ax.set_title(f"{metric} by Division — {sel}")
            if metric in ("Revenue", "Avg Order Value"):
                ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.legend(fontsize=7)
            ax.grid()
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        fig, ax = plt.subplots(figsize=(4.4, 3))
        try:
            cur, prev, cur_lbl, prev_lbl = comparison_frames(dff, mode)
            if mode == "None":
                s = period_series(dff, metric)
                x = np.arange(len(s))
                ax.bar(x, s.values, color=A1, edgecolor="none", width=0.6)
                ax.set_xticks(x)
                ax.set_xticklabels(period_labels(list(s.index), compact=True), fontsize=8)
                ax.set_title(f"{metric} by Period")
            elif cur is None or prev is None or len(cur) == 0 or len(prev) == 0:
                chart_none(ax, f"{mode} unavailable")
            elif mode == "MoM":
                vals = [metric_value(prev, metric), metric_value(cur, metric)]
                ax.bar([0, 1], vals, color=[A3, A1], edgecolor="none", width=0.55)
                ax.set_xticks([0, 1])
                ax.set_xticklabels([prev_lbl, cur_lbl], fontsize=8)
                ax.set_title(f"{mode} comparison")
            else:
                cur_s = period_series(cur, metric)
                prev_s = period_series(prev, metric)
                common_months = sorted(set(cur_s.index.month).intersection(set(prev_s.index.month)))
                if not common_months:
                    chart_none(ax, f"{mode} unavailable")
                else:
                    cur_vals = [cur_s[cur_s.index.month == m].sum() for m in common_months]
                    prev_vals = [prev_s[prev_s.index.month == m].sum() for m in common_months]
                    x = np.arange(len(common_months))
                    ax.bar(x - 0.18, prev_vals, 0.34, color=A3, edgecolor="none", label=prev_lbl)
                    ax.bar(x + 0.18, cur_vals, 0.34, color=A1, edgecolor="none", label=cur_lbl)
                    ax.set_xticks(x)
                    ax.set_xticklabels([MONTHS.get(m, str(m)) for m in common_months], fontsize=8)
                    ax.legend(fontsize=7)
                    ax.set_title(mode)
            if metric in ("Revenue", "Avg Order Value"):
                ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[2]:
        fig, ax = plt.subplots(figsize=(4.4, 3))
        try:
            s = period_series(dff, metric)
            growth = s.pct_change() * 100
            x = np.arange(len(growth))
            bar_cols = [A3 if pd.notna(v) and v >= 0 else DANGER for v in growth.fillna(0).values]
            ax.bar(x, growth.fillna(0).values, color=bar_cols, edgecolor="none", width=0.6)
            ax.axhline(0, color=BORDER, linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels(period_labels(list(growth.index), compact=True), fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_pct))
            ax.set_title(f"Period Growth — {metric}")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    row2 = st.columns([1.2, 1, 1])
    with row2[0]:
        fig, ax = plt.subplots(figsize=(5.1, 3))
        try:
            pivot = dff.groupby(["Dealer", "YearMonthDate"])["Revenue"].sum().unstack(fill_value=0)
            top15 = dff.groupby("Dealer")["Revenue"].sum().nlargest(15).index
            pivot = pivot.loc[pivot.index.intersection(top15)]
            if not pivot.empty:
                im = ax.imshow(pivot.values, aspect="auto", cmap="Reds", interpolation="nearest")
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index, fontsize=6)
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels(period_labels(list(pivot.columns), compact=True), fontsize=8)
                plt.colorbar(im, ax=ax, label="Rev £", pad=0.02)
            ax.set_title("Revenue Heatmap – Top 15 Dealers")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[1]:
        st.subheader("Comparison Snapshot")
        cur, prev, cur_lbl, prev_lbl = comparison_frames(dff, mode)
        if cur is None or prev is None or len(cur) == 0 or len(prev) == 0:
            st.write(f"{mode}: unavailable for current filter")
        else:
            cur_val = metric_value(cur, metric)
            prev_val = metric_value(prev, metric)
            delta = cur_val - prev_val
            delta_pct = (delta / prev_val * 100) if prev_val else np.nan
            show_currency = metric in ("Revenue", "Avg Order Value")
            fmt = (lambda v: f"£{v:,.0f}") if show_currency else (lambda v: f"{v:,.0f}")
            metric_card_row([
                ("Current", fmt(cur_val)),
                ("Previous", fmt(prev_val)),
                ("Delta", fmt(delta)),
                ("Delta %", "—" if pd.isna(delta_pct) else f"{delta_pct:.1f}%"),
            ])
    with row2[2]:
        fig, ax = plt.subplots(figsize=(4.4, 3))
        try:
            day_rev = dff.groupby("ProcessDay")["Revenue"].sum()
            ax.bar(day_rev.index, day_rev.values, color=A4, edgecolor="none", width=0.75)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Revenue by Day of Month")
            ax.set_xlabel("Day")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)


def dealer360_tab(df: pd.DataFrame) -> None:
    dealers = sorted(df["Dealer"].unique()) if len(df) else []
    if not dealers:
        st.info("No dealers in current filter")
        return
    dealer = st.selectbox("Dealer", dealers)
    dfd = df[df["Dealer"] == dealer].copy()
    if len(dfd) == 0:
        st.info("No data for selected dealer")
        return

    dealer_rank = dealer_summary(df)
    dealer_rank["Rank"] = range(1, len(dealer_rank) + 1)
    rank_row = dealer_rank[dealer_rank["Dealer"] == dealer]
    rank = int(rank_row["Rank"].iat[0]) if not rank_row.empty else None
    target = 50000
    status = "✓ Above target" if dfd["Revenue"].sum() >= target else ("⚑ Near miss" if dfd["Revenue"].sum() >= target * 0.85 else "✗ Below target")
    metric_card_row([
        ("Revenue", f"£{dfd['Revenue'].sum():,.0f}"),
        ("Transactions", f"{len(dfd):,}"),
        ("Quantity", f"{dfd['Quantity'].sum():,.0f}"),
        ("Unique Parts", f"{dfd['Part_Number'].nunique()}"),
        ("Avg Order", f"£{dfd['Revenue'].mean():,.0f}"),
        ("Rank", f"#{rank}" if rank else "—"),
        ("Threshold", status),
    ])

    row1 = st.columns(3)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(5.1, 3))
        try:
            monthly = period_series(dfd, "Revenue")
            x = np.arange(len(monthly))
            ax.bar(x, monthly.values, color=A1, alpha=0.35, edgecolor="none")
            ax.plot(x, monthly.values, color=A2, linewidth=2, marker="o", markersize=5)
            ax.set_xticks(x)
            ax.set_xticklabels(period_labels(list(monthly.index), compact=True), fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Monthly Revenue")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            tp = dfd.groupby(["Part_Number", "PartDesc"])["Revenue"].sum().reset_index().nlargest(10, "Revenue").sort_values("Revenue")
            ax.barh(range(len(tp)), tp["Revenue"].values, color=A4, edgecolor="none")
            ax.set_yticks(range(len(tp)))
            ax.set_yticklabels(tp["Part_Number"], fontsize=7)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top Parts")
            ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
        if 'tp' in locals() and len(tp):
            part = st.selectbox("Inspect part rows", tp["Part_Number"].tolist())
            st.dataframe(dfd[dfd["Part_Number"] == part].head(500), use_container_width=True, hide_index=True)
    with row1[2]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            mix = dfd.groupby("PP Division")["Revenue"].sum()
            ax.pie(mix, labels=mix.index, autopct="%1.0f%%", colors=[A1, A3, A4][:len(mix)], startangle=100, wedgeprops=dict(edgecolor=BG, linewidth=2), textprops=dict(color=TEXT, fontsize=8))
            ax.set_title("Division Mix")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    row2 = st.columns(3)
    with row2[0]:
        fig, ax = plt.subplots(figsize=(5.1, 3))
        try:
            q95 = dfd["Revenue"].quantile(0.95) if len(dfd) else 0
            ax.hist(dfd[dfd["Revenue"] <= q95]["Revenue"], bins=25, color=A3, edgecolor="none", alpha=0.8)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
            ax.set_title("Order Value Distribution")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[1]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            days = dfd.groupby("ProcessDay")["Revenue"].sum()
            ax.bar(days.index, days.values, color=A2, edgecolor="none", width=0.75)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Day-of-Month Pattern")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[2]:
        st.subheader("Dealer Scorecard")
        top_div = dfd.groupby("PP Division")["Revenue"].sum().idxmax() if len(dfd) else "—"
        scorecard = pd.DataFrame({
            "Metric": ["Top division", "Customer area", "Median order", "Largest order", "Active months", "Parts per txn"],
            "Value": [
                top_div,
                ", ".join(sorted(dfd["Customer Area"].astype(str).unique())[:3]),
                f"£{dfd['Revenue'].median():,.0f}",
                f"£{dfd['Revenue'].max():,.0f}",
                f"{dfd['YearMonthDate'].nunique()}",
                f"{dfd['Part_Number'].nunique() / max(len(dfd), 1):.2f}",
            ],
        })
        st.dataframe(scorecard, use_container_width=True, hide_index=True)


def territory_tab(df: pd.DataFrame) -> None:
    terr = territory_field(df)
    if terr not in df.columns:
        st.info("No territory-style field available")
        return
    st.subheader(f"Territory View · using {terr}")
    summary = df.groupby(terr).agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Dealers=("Dealer", "nunique"),
        Transactions=("Revenue", "count"),
    ).reset_index().sort_values("Revenue", ascending=False)

    row1 = st.columns(3)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            ax.bar(summary[terr], summary["Revenue"], color=A1, edgecolor="none", width=0.55)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title(f"Revenue by {terr}")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            ax.bar(summary[terr], summary["Dealers"], color=A3, edgecolor="none", width=0.55)
            ax.set_title(f"Active Dealers by {terr}")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[2]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            terr_month = df.groupby(["YearMonthDate", terr])["Revenue"].sum().unstack(fill_value=0)
            x = np.arange(len(terr_month.index))
            for i, col in enumerate(terr_month.columns):
                color = [A1, A3, A4, A2][i % 4]
                ax.plot(x, terr_month[col].values, marker="o", linewidth=2, color=color, label=str(col), markersize=4)
            ax.set_xticks(x)
            ax.set_xticklabels(period_labels(list(terr_month.index), compact=True), fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title(f"{terr} Trend")
            ax.legend(fontsize=7)
            ax.grid()
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    row2 = st.columns([2, 1])
    with row2[0]:
        detail = df.groupby([terr, "Dealer"])["Revenue"].sum().reset_index()
        rows = []
        for area_name, sub in detail.groupby(terr):
            top = sub.sort_values("Revenue", ascending=False).iloc[0]
            bot = sub.sort_values("Revenue", ascending=True).iloc[0]
            rows.append([area_name, top["Dealer"], top["Revenue"], bot["Dealer"], bot["Revenue"]])
        terr_table = pd.DataFrame(rows, columns=[terr, "TopDealer", "TopRevenue", "BottomDealer", "BottomRevenue"])
        st.dataframe(terr_table, use_container_width=True, hide_index=True)
    with row2[1]:
        st.subheader("Threshold Miss Snapshot")
        thresh = threshold_action_frame(df, 50000, 0.15, 5, "Overall")
        if thresh is not None and len(thresh):
            merged = thresh.merge(df[["Dealer", terr]].drop_duplicates(), on="Dealer", how="left")
            miss = merged[merged["Status"] != "✓ Exceeds"].groupby(terr).agg(Missed=("Dealer", "nunique"), Gap=("Gap", "sum")).reset_index().sort_values("Gap", ascending=False)
            st.dataframe(miss, use_container_width=True, hide_index=True)
        else:
            st.write("Threshold analysis not available for current filter")


def insights_tab(df: pd.DataFrame) -> None:
    insights = insights_snapshot(df)
    row1 = st.columns(3)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            decomp = revenue_decomposition(df)
            if decomp is None:
                chart_none(ax, "Need at least two periods")
            else:
                colors = [A3, A1 if v >= 0 else DANGER, A1 if decomp["Value"].iloc[2] >= 0 else DANGER, A1 if decomp["Value"].iloc[3] >= 0 else DANGER, A2]
                vals = decomp["Value"].tolist()
                labels = decomp["Step"].tolist()
                ax.bar(range(len(vals)), vals, color=colors, edgecolor="none")
                ax.set_xticks(range(len(vals)))
                ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
                ax.set_title("Revenue Change Decomposition")
                ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        st.subheader("Top Gains / Declines")
        gains = insights.get("gains", pd.DataFrame()).head(5)
        declines = insights.get("declines", pd.DataFrame()).head(5)
        st.write("Gains")
        st.dataframe(gains[[c for c in ["Dealer", "DeltaRevenue", "DeltaPct"] if c in gains.columns]], use_container_width=True, hide_index=True)
        st.write("Declines")
        st.dataframe(declines[[c for c in ["Dealer", "DeltaRevenue", "DeltaPct"] if c in declines.columns]], use_container_width=True, hide_index=True)
    with row1[2]:
        st.subheader("Anomaly Detection")
        spikes = insights.get("spikes", pd.DataFrame()).head(5)
        dormant = insights.get("dormant", pd.DataFrame()).head(5)
        outliers = insights.get("outliers", pd.DataFrame()).head(5)
        if len(spikes):
            st.write("Revenue spikes")
            st.dataframe(spikes[[c for c in ["Dealer", "SpikeMultiple", "LatestRevenue"] if c in spikes.columns]], use_container_width=True, hide_index=True)
        if len(dormant):
            st.write("Dormant dealers")
            st.dataframe(dormant, use_container_width=True, hide_index=True)
        if len(outliers):
            st.write("Large orders")
            st.dataframe(outliers, use_container_width=True, hide_index=True)

    row2 = st.columns(3)
    with row2[0]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            mix_shift = insights.get("mix_shift", pd.DataFrame()).head(6)
            if mix_shift is None or len(mix_shift) == 0:
                chart_none(ax, "Need at least two periods")
            else:
                colors = [A1 if v >= 0 else DANGER for v in mix_shift["ShareChangePctPts"]]
                ax.bar(mix_shift["Division"], mix_shift["ShareChangePctPts"], color=colors, edgecolor="none")
                ax.axhline(0, color=BORDER, linewidth=1)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f} pp"))
                ax.set_title("Division Mix Shift")
                ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[1]:
        fig, ax = plt.subplots(figsize=(4.8, 3))
        try:
            out = insights.get("outliers", pd.DataFrame()).head(10).sort_values("Revenue")
            if len(out) == 0:
                chart_none(ax, "No outliers detected")
            else:
                ax.barh(range(len(out)), out["Revenue"], color=A4, edgecolor="none")
                ax.set_yticks(range(len(out)))
                ax.set_yticklabels(out["Dealer"], fontsize=7)
                ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
                ax.set_title("Largest Orders")
                ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[2]:
        st.subheader("Operational Takeaways")
        notes: list[str] = []
        if len(insights.get("gains", [])):
            notes.append(f"Top gainer: {insights['gains'].iloc[0]['Dealer']}")
        if len(insights.get("declines", [])):
            notes.append(f"Biggest decline: {insights['declines'].iloc[0]['Dealer']}")
        if len(insights.get("spikes", [])):
            notes.append(f"Investigate spike dealer(s): {', '.join(insights['spikes']['Dealer'].head(3).tolist())}")
        if len(insights.get("dormant", [])):
            notes.append(f"Re-activate dormant dealer(s): {', '.join(insights['dormant']['Dealer'].head(3).tolist())}")
        if not notes:
            notes = ["No material anomalies in the current filtered view."]
        for note in notes:
            st.write("• " + note)


def threshold_tab(df: pd.DataFrame) -> pd.DataFrame | None:
    row = st.columns([1, 1, 1, 1])
    target = row[0].number_input("Revenue Target £", min_value=0.0, value=50000.0, step=1000.0)
    window_pct = row[1].number_input("Near-Miss Window %", min_value=0.0, max_value=100.0, value=15.0, step=1.0)
    min_txn = int(row[2].number_input("Min Transactions", min_value=0, value=5, step=1))
    group = row[3].selectbox("Group by", ["Overall", "PP Division", "Customer Area", "Monthly"])

    s = threshold_action_frame(df, target, window_pct / 100.0, min_txn, group)
    if s is None or len(s) == 0:
        st.info("No threshold rows for current selection")
        return None

    above = s[s["Status"] == "✓ Exceeds"]
    near = s[s["Status"] == "⚑ Near Miss"]
    below = s[s["Status"] == "✗ Below"]
    metric_card_row([
        ("Exceeds", str(len(above))),
        ("Near Miss", str(len(near))),
        ("Below", str(len(below))),
        ("Chase Gap", f"£{near['Gap'].sum():,.0f}"),
    ])

    row1 = st.columns([1.5, 1])
    with row1[0]:
        show = s.copy()
        show["Revenue"] = show["Revenue"].map(lambda v: f"£{v:,.0f}")
        show["Gap"] = show["Gap"].map(lambda v: f"£{v:,.0f}")
        show["GapPct"] = show["GapPct"].map(lambda v: f"{v:.1f}%")
        if "UnitsToTarget" in show.columns:
            show["UnitsToTarget"] = show["UnitsToTarget"].fillna(0).map(lambda v: f"{int(v):,}")
        st.dataframe(show[[c for c in ["Dealer", "GroupValue", "Revenue", "Gap", "GapPct", "UnitsToTarget", "RecommendedPart", "Action", "Status"] if c in show.columns]], use_container_width=True, hide_index=True, height=500)
    with row1[1]:
        f1, ax1 = plt.subplots(figsize=(4.8, 2.2))
        try:
            if len(near):
                nm = near.sort_values("Gap", ascending=False).head(15).sort_values("Revenue")
                ax1.barh(range(len(nm)), nm["Revenue"], color=WARN, edgecolor="none", height=0.6)
                ax1.axvline(target, color=A2, linewidth=2, linestyle="--", label=f"Target £{target:,.0f}")
                ax1.set_yticks(range(len(nm)))
                ax1.set_yticklabels(nm["Dealer"], fontsize=6)
                ax1.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
                ax1.set_title("Near-Miss Dealers")
                ax1.legend(fontsize=7)
                ax1.grid(axis="x")
            else:
                chart_none(ax1, "No near misses")
        except Exception as e:
            chart_none(ax1, str(e))
        safe_plot(f1)

        f2, ax2 = plt.subplots(figsize=(4.8, 2.2))
        try:
            pie_data = [(len(above), "✓ Exceeds", A3), (len(near), "⚑ Near Miss", WARN), (len(below), "✗ Below", DANGER)]
            pie_data = [(v, l, c) for v, l, c in pie_data if v > 0]
            if pie_data:
                vs, ls, cs = zip(*pie_data)
                ax2.pie(vs, labels=ls, colors=cs, autopct="%1.0f%%", startangle=90, wedgeprops=dict(edgecolor=BG, linewidth=2), textprops=dict(color=TEXT, fontsize=8))
            ax2.set_title("Dealer Status Distribution")
        except Exception as e:
            chart_none(ax2, str(e))
        safe_plot(f2)

        f3, ax3 = plt.subplots(figsize=(4.8, 2.2))
        try:
            actions = s[s["Action"] != "No action"].head(12).sort_values("UnitsToTarget")
            if len(actions):
                ax3.barh(range(len(actions)), actions["UnitsToTarget"].fillna(0), color=A4, edgecolor="none")
                ax3.set_yticks(range(len(actions)))
                ax3.set_yticklabels(actions["Dealer"], fontsize=6)
                ax3.set_title("Estimated Extra Units Needed")
                ax3.grid(axis="x")
            else:
                chart_none(ax3, "No action rows")
        except Exception as e:
            chart_none(ax3, str(e))
        safe_plot(f3)
    return s


def product_tab(df: pd.DataFrame) -> None:
    c1, c2 = st.columns([1, 1])
    n = max(1, int(c1.number_input("Top N", min_value=1, value=20, step=1)))
    sort_name = c2.selectbox("Sort", ["Revenue", "Quantity", "Transaction Count", "Avg Price"])
    smap = {"Revenue": "Revenue", "Quantity": "Quantity", "Transaction Count": "Txns", "Avg Price": "AvgPrice"}
    scol = smap[sort_name]

    agg = df.groupby(["Part_Number", "PartDesc"]).agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Txns=("Revenue", "count"),
        AvgPrice=("Revenue", "mean"),
    ).reset_index()
    top = agg.nlargest(n, scol)

    row1 = st.columns(3)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            tp = top.nlargest(15, "Revenue").sort_values("Revenue")
            ax.barh(range(len(tp)), tp["Revenue"], color=A1, edgecolor="none", height=0.65)
            ax.set_yticks(range(len(tp)))
            ax.set_yticklabels(tp["Part_Number"], fontsize=6)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top Parts – Revenue")
            ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            tq = top.nlargest(15, "Quantity").sort_values("Quantity")
            ax.barh(range(len(tq)), tq["Quantity"], color=A3, edgecolor="none", height=0.65)
            ax.set_yticks(range(len(tq)))
            ax.set_yticklabels(tq["Part_Number"], fontsize=6)
            ax.set_title("Top Parts – Quantity")
            ax.grid(axis="x")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[2]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            pr = df.groupby("Part_Number")["Revenue"].sum().sort_values(ascending=False)
            cum = pr.cumsum() / pr.sum() * 100
            ax.plot(range(len(cum)), cum.values, color=A1, linewidth=2)
            ax.fill_between(range(len(cum)), cum.values, alpha=0.12, color=A1)
            ax.axhline(80, color=WARN, linestyle="--", linewidth=1)
            n80 = int((cum <= 80).sum())
            ax.axvline(n80, color=WARN, linestyle=":", linewidth=1)
            ax.text(n80 + 1, 4, f"{n80} parts", color=WARN, fontsize=7)
            ax.set_xlabel("Parts (ranked)")
            ax.set_ylabel("Cumulative %")
            ax.set_title("Parts Revenue Pareto")
            ax.grid()
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    row2 = st.columns(3)
    with row2[0]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            t5 = df.groupby("Part_Number")["Revenue"].sum().nlargest(5).index
            ms = sorted(df["ProcessMonth"].unique())
            for i, p in enumerate(t5):
                part_month = df[df["Part_Number"] == p].groupby("ProcessMonth")["Revenue"].sum()
                ax.plot(part_month.index, part_month.values, marker="o", linewidth=2, color=[A1, A3, A4, A2, WARN][i], label=p[:12], markersize=4)
            ax.set_xticks(ms)
            ax.set_xticklabels([MONTHS.get(int(m), "") for m in ms], fontsize=8)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Top 5 Parts – Monthly Trend")
            ax.legend(fontsize=7)
            ax.grid()
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[1]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            avg_p = df.groupby("Part_Number")["Revenue"].mean()
            q95 = avg_p.quantile(0.95)
            ax.hist(avg_p[avg_p <= q95], bins=40, color=A4, edgecolor="none", alpha=0.85)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.0f}"))
            ax.set_title("Avg Transaction Value – Distribution")
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[2]:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        try:
            mat = df.groupby(["PP Division", "Customer Area"])["Revenue"].sum().unstack(fill_value=0)
            x = np.arange(len(mat.index))
            w = 0.3
            for i, col in enumerate(mat.columns):
                ax.bar(x + (i - len(mat.columns)/2 + 0.5) * w, mat[col], w, color=[A2, A3][i % 2], edgecolor="none", label=col)
            ax.set_xticks(x)
            ax.set_xticklabels(mat.index, fontsize=9)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Division × Category Revenue")
            ax.legend(fontsize=8)
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)

    st.dataframe(top.head(max(20, n)), use_container_width=True, hide_index=True)


def compare_tab(df: pd.DataFrame) -> None:
    dealers = sorted(df["Dealer"].unique())
    if len(dealers) < 2:
        st.info("Need at least two dealers")
        return
    c1, c2 = st.columns(2)
    da = c1.selectbox("Dealer A", dealers, index=0)
    db_default = 1 if len(dealers) > 1 else 0
    db = c2.selectbox("Dealer B", dealers, index=db_default)
    if da == db:
        st.info("Select two different dealers to compare")
        return

    dfa = df[df["Dealer"] == da]
    dfb = df[df["Dealer"] == db]
    ms = sorted(df["ProcessMonth"].unique())

    row1 = st.columns(2)
    with row1[0]:
        fig, ax = plt.subplots(figsize=(5.5, 3))
        try:
            ra = [dfa[dfa["ProcessMonth"] == m]["Revenue"].sum() for m in ms]
            rb = [dfb[dfb["ProcessMonth"] == m]["Revenue"].sum() for m in ms]
            x = np.arange(len(ms))
            ax.bar(x - 0.2, ra, 0.35, color=A1, edgecolor="none", label=da[:16])
            ax.bar(x + 0.2, rb, 0.35, color=A2, edgecolor="none", label=db[:16])
            ax.set_xticks(x)
            ax.set_xticklabels([MONTHS.get(m, "") for m in ms])
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Monthly Revenue")
            ax.legend(fontsize=8)
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row1[1]:
        fig = plt.figure(figsize=(4.5, 3))
        try:
            ax = fig.add_subplot(111, polar=True)
            all_rev = df.groupby("Dealer")["Revenue"].sum()
            all_qty = df.groupby("Dealer")["Quantity"].sum()
            all_txn = df.groupby("Dealer").size()
            all_parts = df.groupby("Dealer")["Part_Number"].nunique()
            all_avg = df.groupby("Dealer")["Revenue"].mean()
            cats = ["Revenue", "Volume", "Txns", "Variety", "Avg Order"]
            ncat = len(cats)
            angles = [n / ncat * 2 * np.pi for n in range(ncat)] + [0]
            for dealer, color in [(da, A1), (db, A2)]:
                vals = [
                    all_rev.get(dealer, 0) / max(all_rev.max(), 1),
                    all_qty.get(dealer, 0) / max(all_qty.max(), 1),
                    all_txn.get(dealer, 0) / max(all_txn.max(), 1),
                    all_parts.get(dealer, 0) / max(all_parts.max(), 1),
                    all_avg.get(dealer, 0) / max(all_avg.max(), 1),
                ]
                vp = vals + [vals[0]]
                ax.plot(angles, vp, "o-", linewidth=2, color=color, label=dealer[:16])
                ax.fill(angles, vp, alpha=0.1, color=color)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(cats, size=8)
            ax.set_ylim(0, 1)
            ax.set_yticklabels([])
            ax.set_title("Performance Radar", pad=14)
            ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
            ax.grid(color=BORDER)
        except Exception as e:
            fig.clf()
            ax2 = fig.add_subplot(111)
            chart_none(ax2, str(e))
        safe_plot(fig)

    row2 = st.columns(2)
    with row2[0]:
        fig, ax = plt.subplots(figsize=(5.5, 3))
        try:
            divs = sorted(df["PP Division"].unique())
            ra_d = [dfa[dfa["PP Division"] == d]["Revenue"].sum() for d in divs]
            rb_d = [dfb[dfb["PP Division"] == d]["Revenue"].sum() for d in divs]
            x = np.arange(len(divs))
            ax.bar(x - 0.2, ra_d, 0.35, color=A1, edgecolor="none", label=da[:16])
            ax.bar(x + 0.2, rb_d, 0.35, color=A2, edgecolor="none", label=db[:16])
            ax.set_xticks(x)
            ax.set_xticklabels(divs)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_gbp))
            ax.set_title("Revenue by Division")
            ax.legend(fontsize=8)
            ax.grid(axis="y")
        except Exception as e:
            chart_none(ax, str(e))
        safe_plot(fig)
    with row2[1]:
        st.subheader("Scorecard")
        score = pd.DataFrame({
            "Metric": ["Total Revenue", "Transactions", "Total Qty", "Unique Parts", "Avg Order £", "Median Order £", "Max Order £", "Top Division"],
            da: [
                f"£{dfa['Revenue'].sum():,.0f}",
                f"{len(dfa):,}",
                f"{dfa['Quantity'].sum():,.0f}",
                f"{dfa['Part_Number'].nunique()}",
                f"£{dfa['Revenue'].mean():.2f}",
                f"£{dfa['Revenue'].median():.2f}",
                f"£{dfa['Revenue'].max():,.2f}",
                dfa.groupby("PP Division")["Revenue"].sum().idxmax() if len(dfa) > 0 else "—",
            ],
            db: [
                f"£{dfb['Revenue'].sum():,.0f}",
                f"{len(dfb):,}",
                f"{dfb['Quantity'].sum():,.0f}",
                f"{dfb['Part_Number'].nunique()}",
                f"£{dfb['Revenue'].mean():.2f}",
                f"£{dfb['Revenue'].median():.2f}",
                f"£{dfb['Revenue'].max():,.2f}",
                dfb.groupby("PP Division")["Revenue"].sum().idxmax() if len(dfb) > 0 else "—",
            ],
        })
        st.dataframe(score, use_container_width=True, hide_index=True)
        rankings = dealer_summary(df).copy()
        rankings.insert(0, "Rank", range(1, len(rankings) + 1))
        st.dataframe(rankings, use_container_width=True, hide_index=True, height=300)


def export_tab(df: pd.DataFrame, thresh_df: pd.DataFrame | None) -> None:
    st.subheader("Export Centre")
    dealer_csv = export_dealer_summary(df)
    monthly_csv = export_monthly_breakdown(df)
    product_csv = export_product_rankings(df)
    exec_pdf = cached_pdf(df)
    chart_zip = cached_chart_zip(df)

    st.download_button("Executive PDF Summary", exec_pdf, file_name="dealer_exec_summary.pdf", mime="application/pdf")
    st.download_button("Dealer Summary CSV", df_to_csv_bytes(dealer_csv), file_name="dealer_summary.csv", mime="text/csv")
    st.download_button("Monthly Breakdown CSV", df_to_csv_bytes(monthly_csv), file_name="monthly_breakdown.csv", mime="text/csv")
    if thresh_df is not None and len(thresh_df):
        st.download_button("Threshold Report CSV", df_to_csv_bytes(thresh_df), file_name="threshold_report.csv", mime="text/csv")
    st.download_button("Product Rankings CSV", df_to_csv_bytes(product_csv), file_name="product_rankings.csv", mime="text/csv")
    st.download_button("Charts PNG Pack", chart_zip, file_name="dealer_charts.zip", mime="application/zip")
    st.download_button("Full Filtered Dataset CSV", df_to_csv_bytes(df), file_name="filtered_dataset.csv", mime="text/csv")


def main() -> None:
    st.title("Dealer Analytics Platform")
    st.markdown("<div class='small-note'>Browser version of your original dealer analytics app. Upload the same Excel file used by the desktop version.</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload dealer data Excel file", type=["xlsx", "xls"])
    if uploaded is None:
        st.info("Upload the Excel file to start. This Streamlit app is designed so the dealer network can use it through a browser link.")
        return

    try:
        df_raw = cached_load_excel(uploaded.getvalue())
    except Exception as e:
        st.error(f"Load failed: {e}")
        return

    info = filter_info(df_raw)
    st.caption(f"Loaded {info['rows']:,} rows · {info['dealers']} dealers · £{info['revenue']/1e6:.2f}M")
    filters = sidebar_filters(df_raw)
    df = apply_filters(df_raw, filters)
    finfo = filter_info(df)
    st.sidebar.markdown(f"**Showing**  \\n{finfo['rows']:,} rows  \\n{finfo['dealers']} dealers  \\n£{finfo['revenue']:,.0f}")

    if len(df) == 0:
        st.warning("No rows remain after filtering")
        return

    tabs = st.tabs([
        "Dashboard",
        "Explorer",
        "Trends",
        "Dealer 360",
        "Territory",
        "Insights",
        "Thresholds",
        "Products",
        "Compare",
        "Export",
    ])

    with tabs[0]:
        dashboard_tab(df)
    with tabs[1]:
        explorer_tab(df)
    with tabs[2]:
        trends_tab(df)
    with tabs[3]:
        dealer360_tab(df)
    with tabs[4]:
        territory_tab(df)
    with tabs[5]:
        insights_tab(df)
    with tabs[6]:
        thresh_df = threshold_tab(df)
        st.session_state["threshold_df"] = thresh_df
    with tabs[7]:
        product_tab(df)
    with tabs[8]:
        compare_tab(df)
    with tabs[9]:
        export_tab(df, st.session_state.get("threshold_df"))


if __name__ == "__main__":
    main()