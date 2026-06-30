import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from urllib.error import HTTPError, URLError

# =========================
# 1. FRED 数据
# =========================

BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

def load_fred(series_id):
    df = pd.read_csv(BASE + series_id)
    df.columns = ["DATE", series_id]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("DATE")


# =========================
# 2. World Bank 黄金月度数据
# =========================

def load_world_bank_gold():
    """
    World Bank Commodity Price Data, Pink Sheet, monthly.
    Gold column is usually named GOLD.
    Unit: USD per troy ounce.
    """
    url = (
        "https://thedocs.worldbank.org/en/doc/"
        "5d903e848db1d1b83e0ec8f744e55570-0350012021/"
        "related/CMO-Historical-Data-Monthly.xlsx"
    )

    raw = pd.read_excel(url, sheet_name="Monthly Prices", header=None)

    # 找到数据开始行，例如 1960M01
    first_col = raw.iloc[:, 0].astype(str)
    data_start_candidates = raw.index[first_col.str.match(r"^\d{4}M\d{2}$", na=False)]

    if len(data_start_candidates) == 0:
        raise ValueError("没有在 World Bank Excel 中找到形如 1960M01 的月度日期行。")

    data_start = data_start_candidates[0]

    # 在数据开始前 10 行内找包含 GOLD 的表头行
    header_row = None
    for i in range(max(0, data_start - 10), data_start):
        row_values = raw.iloc[i].astype(str).str.strip().str.upper()
        if (row_values == "GOLD").any():
            header_row = i
            break

    if header_row is None:
        raise ValueError("没有在 World Bank Excel 中找到 GOLD 表头。")

    df = raw.iloc[data_start:].copy()
    df.columns = raw.iloc[header_row]

    # 第一列是日期
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "DATE"})

    # 找 GOLD 列
    gold_col = None
    for col in df.columns:
        if str(col).strip().upper() == "GOLD":
            gold_col = col
            break

    if gold_col is None:
        raise ValueError("没有找到 GOLD 列。")

    df = df[["DATE", gold_col]].copy()
    df["DATE"] = (
        df["DATE"]
        .astype(str)
        .str.replace(r"^(\d{4})M(\d{2})$", r"\1-\2-01", regex=True)
    )
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df[gold_col] = pd.to_numeric(df[gold_col], errors="coerce")

    df = df.dropna(subset=["DATE", gold_col])
    df = df.rename(columns={gold_col: "Gold_Price_USD_per_oz"})
    df = df.set_index("DATE")

    return df


# =========================
# 3. 下载并整理数据
# =========================

unrate = load_fred("UNRATE")
fedfunds = load_fred("FEDFUNDS")
usrec = load_fred("USREC")

try:
    gold_daily = load_fred("GOLDAMGBD228NLBM")
    gold = gold_daily.resample("MS").mean()
    gold = gold.rename(columns={"GOLDAMGBD228NLBM": "Gold_Price_USD_per_oz"})
    gold_source = "FRED GOLDAMGBD228NLBM"
except Exception as e:
    print("FRED 黄金序列读取失败，改用 World Bank Pink Sheet 月度黄金数据。")
    print("错误信息：", repr(e))
    gold = load_world_bank_gold()
    gold_source = "World Bank Pink Sheet GOLD"


start = pd.Timestamp("1968-01-01")

end = min(
    unrate.dropna().index.max(),
    fedfunds.dropna().index.max(),
    usrec.dropna().index.max(),
    gold.dropna().index.max(),
)

unrate = unrate.loc[start:end]
fedfunds = fedfunds.loc[start:end]
usrec = usrec.loc[start:end]
gold = gold.loc[start:end]


# =========================
# 4. 画衰退阴影
# =========================

def shade_recessions(ax, rec_df):
    rec = rec_df.iloc[:, 0].fillna(0).astype(int)

    in_rec = False
    rec_start = None

    for dt, val in rec.items():
        if val == 1 and not in_rec:
            rec_start = dt
            in_rec = True
        elif val == 0 and in_rec:
            ax.axvspan(rec_start, dt, alpha=0.15)
            in_rec = False

    if in_rec:
        ax.axvspan(rec_start, rec.index.max(), alpha=0.15)


# =========================
# 5. 画图
# =========================

fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)

def plot_series(ax, df, col, linewidth=1.8):
    x = df.index.to_pydatetime()
    y = df[col].to_numpy()
    ax.plot(x, y, linewidth=linewidth)

def shade_recessions(ax, rec_df):
    rec = rec_df.iloc[:, 0].fillna(0).astype(int)

    in_rec = False
    rec_start = None

    for dt, val in rec.items():
        dt_py = dt.to_pydatetime()

        if val == 1 and not in_rec:
            rec_start = dt_py
            in_rec = True
        elif val == 0 and in_rec:
            ax.axvspan(rec_start, dt_py, alpha=0.15)
            in_rec = False

    if in_rec:
        ax.axvspan(rec_start, rec.index.max().to_pydatetime(), alpha=0.15)


plot_series(axes[0], unrate, "UNRATE")
shade_recessions(axes[0], usrec)
axes[0].set_title(
    "U.S. Unemployment Rate, Federal Funds Rate, and Gold Price (1968–2026)",
    fontsize=15
)
axes[0].set_ylabel("Unemployment Rate (%)")
axes[0].grid(True, alpha=0.3)


plot_series(axes[1], fedfunds, "FEDFUNDS")
shade_recessions(axes[1], usrec)
axes[1].set_ylabel("Fed Funds Rate (%)")
axes[1].grid(True, alpha=0.3)


plot_series(axes[2], gold, "Gold_Price_USD_per_oz")
shade_recessions(axes[2], usrec)
axes[2].set_yscale("log")
axes[2].set_ylabel("Gold Price (USD/oz, log)")
axes[2].set_xlabel("Year")
axes[2].grid(True, alpha=0.3)


# 1971 尼克松冲击
nixon_date = pd.Timestamp("1971-08-15").to_pydatetime()

axes[2].axvline(nixon_date, linestyle="--", linewidth=1)

axes[2].annotate(
    "1971 Nixon Shock\nend of dollar-gold convertibility",
    xy=(
        nixon_date,
        gold["Gold_Price_USD_per_oz"].dropna().min() * 1.4
    ),
    xytext=(
        pd.Timestamp("1975-01-01").to_pydatetime(),
        gold["Gold_Price_USD_per_oz"].dropna().min() * 2.3
    ),
    arrowprops=dict(arrowstyle="->", linewidth=1),
    fontsize=9,
)

plt.tight_layout()

out_png = Path("us_unemployment_fedfunds_gold_1968_2026.png")
out_csv = Path("us_unemployment_fedfunds_gold_1968_2026.csv")

plt.savefig(out_png, dpi=220, bbox_inches="tight")
plt.show()

combined = pd.concat(
    [
        unrate.rename(columns={"UNRATE": "Unemployment_Rate"}),
        fedfunds.rename(columns={"FEDFUNDS": "Fed_Funds_Effective_Rate"}),
        gold,
        usrec.rename(columns={"USREC": "US_Recession_Indicator"}),
    ],
    axis=1
)

combined.to_csv(out_csv, index_label="DATE")

print("图已保存：", out_png.resolve())
print("数据已保存：", out_csv.resolve())
print("黄金数据来源：", gold_source)
print("共同时间范围：", start.date(), "到", end.date())